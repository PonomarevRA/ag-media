"""Check bounded activity reads, spool ownership and optional worker pressure relief."""

from importlib.util import find_spec
import io
import mmap
import os
from tempfile import TemporaryFile
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch
import weakref


@skipUnless(find_spec("cv2") and find_spec("numpy"), "optional Studio vision runtime")
class WindowReleaseTests(TestCase):
    def setUp(self):
        """Make each deliberately unaligned mapping cover at most two fixture frames."""
        import numpy as np
        from voice_studio.vision.activity import window_release
        from voice_studio.vision.activity.frames import GrayFrames

        self.release = window_release
        self.enterContext(patch.dict(os.environ, AG_MEDIA_PILOT="1", AG_MEDIA_WINDOW_RELEASE="1",
                                    AG_DAG_GRAY_VIEW="0"))
        self.event = self.enterContext(patch.object(window_release.inference_pilot, "event"))
        self.enterContext(patch.object(window_release, "PAGE_BUDGET", mmap.ALLOCATIONGRANULARITY + 48))
        self.storage = self.enterContext(TemporaryFile())
        self.frames = GrayFrames(self.storage, 6, 4)
        self.images = [np.full((4, 6), i, np.uint8) for i in range(5)]
        for image in self.images:
            self.frames.append(image)
        self.scratch = SimpleNamespace(frame=np.empty_like(self.images[0]))
        self.scratch.frame_bytes = memoryview(self.scratch.frame).cast("B")

    def test_rolling_read_keeps_export_and_unmaps_unborrowed_ranges(self):
        """Backtracking and a partial tail cannot change a retained slice or a second read."""
        with self.frames.scoring():
            first = self.frames.borrow(1, None)[:, 1:]
            self.assertFalse(first.flags.writeable)
            earlier = weakref.ref(self.frames._pages.mapping)
            self.assertEqual(self.frames.borrow(3, None)[0, 0], 3)
            middle = self.frames._pages.mapping
            self.assertEqual(self.frames.borrow(4, None)[0, 0], 4)
            self.assertTrue(middle.closed)
            self.assertEqual(self.frames.borrow(0, None)[0, 0], 0)
            self.assertEqual(self.frames[2][0, 0], 2)
        event = self.event.call_args.kwargs
        self.assertEqual((event["mapped"], event["closed"], event["retained"]), (4, 3, 1))
        self.assertLessEqual(event["largest_mapping"], self.release.PAGE_BUDGET)
        self.assertFalse(self.storage.closed)
        self.storage.close()
        self.assertTrue((first == 1).all())
        self.assertFalse(earlier().closed)
        del first
        self.assertIsNone(earlier())

    def test_cancel_releases_reader_and_allows_retry(self):
        """Cancellation closes the active range and a later scoring pass can read again."""
        from voice_studio.core.analysis_cancel import AnalysisCancelled

        with self.assertRaises(AnalysisCancelled), self.frames.scoring():
            self.assertEqual(self.frames.borrow(4, None)[0, 0], 4)
            tail = self.frames._pages.mapping
            with self.assertRaises(RuntimeError):
                self.frames.append(self.images[0])
            with self.assertRaises(RuntimeError), self.frames.scoring():
                self.fail("Replaced active reader")
            raise AnalysisCancelled()
        self.assertTrue(tail.closed)
        self.assertIsNone(self.frames._pages)
        with self.frames.scoring():
            self.assertEqual(self.frames.borrow(1, None)[0, 0], 1)

    def test_partial_map_failure_and_short_input(self):
        """An OS refusal falls back once. A truncated spool must still fail a short read."""
        with self.frames.scoring():
            self.assertEqual(self.frames.borrow(0, None)[0, 0], 0)
            first = self.frames._pages.mapping
            with patch.object(mmap, "mmap", side_effect=OSError) as attempt:
                for index in (2, 4, 0):
                    self.assertEqual(self.frames.borrow(index, self.scratch)[0, 0], index)
                self.assertEqual(attempt.call_count, 1)
            self.assertTrue(first.closed)
        self.assertEqual(self.event.call_args.kwargs["fallback"], "mapping")
        self.storage.truncate(100)
        with self.frames.scoring(), self.assertRaisesRegex(ValueError, "Incomplete"):
            self.frames.borrow(4, self.scratch)
        self.assertEqual(self.event.call_args.kwargs["fallback"], "size")

    def test_disabled_or_memory_only_uses_scratch(self):
        """Neither a missing descriptor nor a disabled pilot requires a mapping."""
        self.frames.storage = io.BytesIO(b"".join(image.tobytes() for image in self.images))
        with self.frames.scoring():
            self.assertIs(self.frames.borrow(0, self.scratch), self.scratch.frame)
        self.assertEqual(self.event.call_args.kwargs["fallback"], "storage")
        self.event.reset_mock()
        for option in ("AG_MEDIA_PILOT", "AG_MEDIA_WINDOW_RELEASE"):
            with patch.dict(os.environ, {option: "0"}), self.frames.scoring():
                self.assertIs(self.frames.borrow(1, self.scratch), self.scratch.frame)
        self.event.assert_not_called()

    def test_native_hook_skips_busy_or_unavailable_runtime(self):
        """Never try another allocator or surface a missing symbol as a failed window."""
        with patch.object(self.release, "resident_mib", return_value=77), \
                patch.object(self.release.sys, "platform", "darwin"), \
                patch.object(self.release.threading, "active_count", return_value=2) as count, \
                patch.object(self.release.ctypes, "CDLL", side_effect=OSError) as load:
            self.release.release_worker_pages()
            load.assert_not_called()
            self.assertEqual(self.event.call_args.kwargs["skipped"], "busy")
            count.return_value = 1
            self.release.release_worker_pages()
            self.assertEqual(self.event.call_args.kwargs["skipped"], "unavailable")

    def test_retire_only_after_final_consume(self):
        """A prepared neighbor owns its spool until consumed. A failed score closes only its own."""
        from voice_studio.workers import light_asd_worker as worker

        args = SimpleNamespace(prepare=None, consume="a", photo_source=None)
        second = self.enterContext(TemporaryFile())
        pending = {"a": (self.storage, {}, None), "b": (second, {}, None)}
        with patch.object(worker, "score_scan", return_value={"ok": True}) as score, \
                patch.object(self.release, "release_worker_pages") as retire:
            worker.run(args, pending=pending)
            self.assertTrue(self.storage.closed)
            self.assertFalse(second.closed)
            retire.assert_not_called()
            args.consume = "b"
            self.assertEqual(worker.run(args, pending=pending), {"ok": True})
            self.assertTrue(second.closed)
            retire.assert_called_once()
            failed = self.enterContext(TemporaryFile())
            pending["b"] = (failed, {}, None)
            score.side_effect = RuntimeError("interrupted")
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                worker.run(args, pending=pending)
            self.assertTrue(failed.closed)
            retire.assert_called_once()
