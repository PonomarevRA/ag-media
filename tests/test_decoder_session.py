"""Contracts for a single source, process-shared slots and measured routing."""
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from fractions import Fraction
import io
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic
import unittest
from unittest.mock import Mock, patch

import numpy as np

from voice_studio.vision import decoder_trial, decoder_session, resident_video
from voice_studio.vision.selective_video import SelectiveReader
from voice_studio.vision.source_clock import SourceClock


class WorkerDecoderTests(unittest.TestCase):
    """A pool lease belongs to one worker and file, even across partial or failed reads."""

    def setUp(self):
        """Enable the worker scope without spawning any subprocesses."""
        self.enterContext(patch.dict(os.environ, AG_DAG_WINDOW_DECODER="1"))
        self.pool = self.enterContext(decoder_session.worker_decoders())
        self.reader = Mock(pending=[])
        self.reader.child.poll.return_value = None

    def test_reuse_then_retire(self):
        """An active borrower cannot be borrowed again and never crosses sources."""
        self.pool.release(("a", 1), self.reader)
        self.reader.end_window.assert_called_once()
        with ThreadPoolExecutor(1) as pool:
            task = pool.submit(copy_context().run, self.pool.borrow, ("a", 1))
            self.assertIsNone(task.result())
        self.assertIs(self.pool.borrow(("a", 1)), self.reader)
        self.assertIsNone(self.pool.borrow(("a", 1)))
        self.pool.release(("a", 1), self.reader)
        self.assertIsNone(self.pool.borrow(("a", 2)))
        self.reader.close.assert_called_once()

    def test_discard_stalled_pair(self):
        """Never return a half-complete pair to the next scan."""
        self.reader.pending = [(3, False, 0)]
        self.reader.drain.side_effect = subprocess.TimeoutExpired("test", .25)
        self.pool.release("a", self.reader)
        self.reader.close.assert_called_once()
        self.assertIsNone(self.pool.borrow("a"))

    def test_incomplete_trial(self):
        """One demand does not qualify the CPU for the rest of this source."""
        directory = self.enterContext(TemporaryDirectory())
        owner = resident_video.NativeReader(Path(directory) / "test.mp4", "mov")
        owner.disabled = False
        owner.session, owner.session_key = self.pool, "a"
        owner.selective = self.reader
        owner.trial = trial = Mock()
        owner.served = 1
        owner.close()
        trial.close.assert_called_once()
        self.reader.close.assert_called_once()
        self.assertIsNone(self.pool.borrow("a"))

    def test_dead_reader(self):
        """Slot state is private to the live child."""
        self.pool.release("a", self.reader)
        self.reader.child.poll.return_value = 1
        self.assertIsNone(self.pool.borrow("a"))
        self.reader.close.assert_called_once()


class TrialTests(unittest.TestCase):
    """Compare warm reads only and make a difference in any channel disqualifying."""

    def test_candidate(self):
        """Account for ties, missing data and already-paid cold setup."""
        self.assertEqual(decoder_trial.choose([5,100,100], [1000,85,84], True), "metal")
        self.assertEqual(decoder_trial.choose([5,100,100], [5,95,95], True), "cpu")
        self.assertEqual(decoder_trial.choose([5,100,100], [1,2,3], False), "cpu")
        self.assertEqual(decoder_trial.choose([5], [1], True), "cpu")

    @patch.dict(os.environ, AG_DAG_GPU_BGR="1", AG_MEDIA_PILOT_DEVICE="auto")
    @patch.object(decoder_trial.sys, "platform", "darwin")
    def test_host_limits(self):
        """Low-memory and CPU-only modes never open a second decoder."""
        for budget, result in [("0", True), ("4608", True), ("2000", False), ("bad", False)]:
            os.environ["AG_DAG_RSS_MIB"] = budget
            self.assertEqual(decoder_trial.allow_trial(), result)
        os.environ.update(AG_DAG_RSS_MIB="4608", AG_MEDIA_PILOT_DEVICE="cpu")
        self.assertFalse(decoder_trial.allow_trial())

    def test_bad_candidate(self):
        """Always keep the CPU frame if the candidate is slow, stale or different."""
        cpu = Mock()
        pixels = np.zeros((2, 2, 3), dtype=np.uint8)
        for result in (np.ones_like(pixels), OSError(), subprocess.TimeoutExpired("metal", 1)):
            extra = Mock()
            extra.request.side_effect = [result]
            trial = decoder_trial.DecoderTrial(None, None, None, None)
            trial.gpu = extra
            winner, returned, done = trial.compare(cpu, 2, pixels, monotonic() + 2, 200)
            self.assertIs(winner, cpu)
            self.assertIs(returned, pixels)
            self.assertTrue(done)
            extra.close.assert_called_once_with(report=False)
            cpu.close.assert_not_called()


class PredictionTests(unittest.TestCase):
    """Exercise the two-slot protocol without a GPU."""

    def setUp(self):
        """Use a bounded clock and a writable transcript for decoder requests."""
        self.enterContext(patch.dict(os.environ, AG_DAG_GPU_BGR="1", AG_DAG_FRAME_SLOTS="0"))
        self.enterContext(patch("voice_studio.vision.selective_video.subprocess.Popen"))
        self.enterContext(patch("voice_studio.vision.selective_video.os.set_blocking"))
        self.reader = SelectiveReader("helper", "video", "mov",
                                      SourceClock(4, 2, 100, Fraction(25), (0,)), "metal", adaptive=True)
        self.addCleanup(self.reader.close)
        self.reader.slots = Mock()
        self.reader.child.stdin = io.BytesIO()
        self.reader._receive = Mock(side_effect=lambda number, slot, deadline: (number, 1, 2, 3))

    def test_reserved_slots(self):
        """A single live crop prevents the reservation. Both replies are checked in order."""
        reader = self.reader
        reader.slots.both_free.return_value = False
        self.assertFalse(reader.queue_pair(1, 2))
        reader.slots.both_free.return_value = True
        self.assertTrue(reader.queue_pair(1, 2))
        self.assertFalse(reader.queue_pair(3, 4))
        self.assertEqual(reader.child.stdin.getvalue(), b"1 3 0\n2 0 1\n")
        self.assertEqual(reader.request(1, monotonic()+1), 1)
        self.assertEqual(reader.request(2, monotonic()+1), 2)
        self.assertEqual((reader.hits, reader.extra_frames), (2, 0))
        self.assertTrue(reader.queue_pair(3, 4))

    def test_unpredicted_position(self):
        """A miss between the two queued positions must force a real rewind."""
        reader = self.reader
        reader.slots.free_slot.return_value = 0
        self.assertTrue(reader.queue_pair(5, 15))
        self.assertEqual(reader.request(8, monotonic()+1), 8)
        self.assertTrue(reader.child.stdin.getvalue().endswith(b"8 1 0\n"))
        self.assertFalse(reader.queue_pair(16, 17))
        self.assertEqual(reader.extra_frames, 2)
        reader.end_window()
        self.assertIsNone(reader.policy.prior)
        self.assertTrue(reader.queue_pair(16, 17))
