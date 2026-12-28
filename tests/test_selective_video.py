"""Contract tests for sparse requests, video presentation order and transport."""
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import io
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic
import unittest
from unittest.mock import Mock, patch

from voice_studio.vision import ocr_session, resident_video
from voice_studio.vision.seek_policy import SeekPolicy
from voice_studio.vision.source_clock import SourceClock, validate
from voice_studio.vision import selective_video as sv


class SelectionTests(unittest.TestCase):
    """Use exact ordinals, including reordered packets and stale responses."""

    def test_keyframe_positions(self):
        """Sort packets by display timestamp, then exclude discard and corrupt keys."""
        stream = dict(width=32, height=16, r_frame_rate="25", avg_frame_rate="25",
                      start_time="0", time_base="1/1000", field_order="progressive",
                      codec_name="h264", pix_fmt="yuv420p", sample_aspect_ratio="1:1", nb_frames=5)
        packets = [dict(pts=i*40, flags=flag) for i, flag in
                   [(0, "K__"), (3, "K__"), (1, "KD_"), (2, "K_C"), (4, "___")]]
        clock = validate(dict(streams=[stream], format=dict(start_time="0"), packets=packets))
        self.assertEqual(clock.keys, (0, 3))
        self.assertEqual(clock.ordinal(121), 4)

    def test_continuation_and_seek(self):
        """Restart only after substantial savings. Charge observed keyframe startup cost."""
        route = SeekPolicy((0, 60, 120))
        self.assertTrue(route.seek(0))
        route.observe(0, True, 1, 100000)
        self.assertFalse(route.seek(40))
        route.observe(40, False, 40, 4000)
        self.assertTrue(route.seek(61))
        route.observe(61, True, 2, 11000)
        self.assertFalse(route.seek(120))
        self.assertFalse(route.seek(114))
        self.assertEqual(route.predicted_savings, 19)

    def test_ordinal_and_slot_validation(self):
        """Neither a prior reply nor a remote slot can satisfy a new request."""
        clock = SourceClock(4, 2, 24, Fraction(24))
        reader = sv.SelectiveReader.__new__(sv.SelectiveReader)
        reader.clock, reader.slots, reader.policy = clock, None, None
        reader.converted = 0
        reader.mode = "cpu"
        reader.bgr = False
        reader.pending = reader.ready = ()
        reader.physical = -1
        reader.child = Mock(stdin=io.BytesIO())
        for number, slot, gpu, width in [(1, 0, 0, 4), (2, 1, 0, 4), (2, 0, 1, 4), (2, 0, 0, 6)]:
            header = sv.HEADER.pack(sv.MAGIC, number, width, 2, 3, 24, gpu, 20, slot)
            with patch.object(sv, "receive", side_effect=lambda pipe, buf, end: buf.__setitem__(slice(None), header)):
                with self.assertRaisesRegex(ValueError, "Unexpected"):
                    reader.request(2, monotonic()+1)

    @patch.dict(os.environ, AG_DAG_SELECTIVE="auto")
    def test_gpu_recovery(self):
        """Retire the failed GPU worker and preserve the deadline and presentation index."""
        with TemporaryDirectory() as folder:
            source = Path(folder)/"test.mp4"
            source.write_bytes(b"video")
            owner = resident_video.NativeReader(source, "mov")
            owner.clock = SourceClock(4, 2, 24, Fraction(24))
            bad = Mock(mode="metal", path=Path("worker"))
            bad.request.side_effect = ValueError("bad surface")
            owner.selective = bad
            deadline = monotonic()+2
            with patch.object(sv, "SelectiveReader") as create:
                self.assertTrue(owner._selected(4, deadline))
                bad.close.assert_called_once()
                create.assert_called_once_with(bad.path, source, "mov", owner.clock, "cpu", adaptive=True)
                create.return_value.request.assert_called_once_with(4, deadline)
                self.assertTrue(owner._selected(4, deadline))
                self.assertEqual((owner.decoded, owner.repeated), (1, 1))
                owner.close()

    @patch.dict(os.environ, AG_DAG_OCR_PRIME="1")
    def test_first_crop(self):
        """Prime only the first crop once. A failed warm reply preserves fallback."""
        for warm, expected in [(["a","b"], ["a","b"]), (None, None), ([], [])]:
            lane = ocr_session.Lane()
            with patch.object(ocr_session.subprocess, "Popen"), ThreadPoolExecutor(1) as pool:
                lane.exchange = Mock(side_effect=[[["a"]], [warm, []], [["c"]]])
                self.assertEqual(lane.read(pool, "test", ["x","y"], monotonic()+3), [expected, []])
                self.assertEqual(lane.read(pool, "test", ["z"], monotonic()+3), [["c"]])
                self.assertEqual([r.args[1] for r in lane.exchange.call_args_list], [["x"], ["x","y"], ["z"]])
                lane.close()

    @patch.dict(os.environ, AG_DAG_OCR_PRIME="1")
    def test_failed_warm_batch(self):
        """A blank startup result cannot mask an unreadable OCR batch."""
        lane = ocr_session.Lane()
        with patch.object(ocr_session.subprocess, "Popen"), ThreadPoolExecutor(1) as pool:
            lane.exchange = Mock(side_effect=[[[]], [None, None]])
            self.assertIsNone(lane.read(pool, "test", ["a", "b"], monotonic()+3))
            self.assertEqual(lane.errors, 1)
            self.assertIsNone(lane.process)

    def test_non_reference_skip_does_not_bias_timings(self):
        """Both routes are priced in positions, even with fewer surfaced frames."""
        policy = SeekPolicy((0, 60))
        policy.observe(0, True, 1, 8000)
        policy.observe(30, False, 12, 3000)
        self.assertEqual(policy.frame_us, 100)
        policy.observe(90, True, 12, 4100)
        self.assertEqual(policy.predicted_savings, 29)
        self.assertEqual(policy.restart_us, 1000)

    def test_no_keyframes(self):
        """Missing metadata is never a reason to guess a new starting point."""
        route = SeekPolicy(())
        route.observe(0, True, 1, 1)
        self.assertFalse(route.seek(100))

    @unittest.skipUnless(os.name == "posix", "POSIX stream")
    def test_short_and_expired(self):
        """Never return a partial plane or extend an expired deadline."""
        read, write = os.pipe()
        with os.fdopen(write, "wb") as writer:
            writer.write(b"short")
        with os.fdopen(read, "rb", buffering=0) as pipe:
            os.set_blocking(pipe.fileno(), False)
            with self.assertRaises(subprocess.TimeoutExpired):
                sv.receive(pipe, bytearray(8), monotonic() - 1)
            with self.assertRaises(ValueError):
                sv.receive(pipe, bytearray(8), monotonic() + 1)
