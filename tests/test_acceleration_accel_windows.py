"""Exercise exact proxy hand-off, cold initialization and bounded worker scheduling."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import MagicMock, patch

from voice_studio.vision import activity_proxies, activity_startup, activity_window_pool, video_revolver
from voice_studio.vision.activity_worker_session import ActivityWorkerSession


class ProxyTests(unittest.TestCase):
    """Run the real window protocol with a small controlled encoder and child."""

    def setUp(self):
        """Keep all generated clips in a disposable test sandbox."""
        self.enterContext(patch.dict(os.environ, AG_MEDIA_PILOT="1", AG_MEDIA_ASD_PROXY="1"))
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.source = self.root / "input.mp4"
        self.source.write_bytes(b"one")
        self.worker = self.enterContext(ActivityWorkerSession(["unused"], [], environment={}))
        self.worker.prepared = set()
        self.requests = []
        self.worker.request = self.exchange
        self.encode = self.enterContext(patch.object(video_revolver, "ffmpeg", side_effect=self.encoder))
        self.enterContext(patch.object(video_revolver, "temporary_directory", self.scratch))
        self.enterContext(patch.object(activity_proxies, "temporary_directory", self.scratch))
        self.enterContext(patch("voice_studio.vision.frame_changes.assist_settings", return_value={}))

    def scratch(self, **options):
        """Preserve normal directory ownership without writing to the Studio project."""
        return TemporaryDirectory(dir=self.root, **options)

    def encoder(self, args, **kwargs):
        """Reflect the current source bytes in the test proxy."""
        Path(args[-1]).write_bytes(self.source.read_bytes())

    def exchange(self, args, timeout):
        """Record the worker verb and observed proxy bytes."""
        self.requests.append((args, Path(args[1]).read_bytes()))
        return {"prepared": "0-1000"} if "--prepare" in args else {"status": "ok"}

    def invoke(self, prepare=False):
        """Use the same native window key for the two phases."""
        return video_revolver.raw_activity_window(self.source, None, 0, "mov", 0, 1000,
                                                 [], None, self.worker, people_count=False, prepare=prepare)

    def test_exact_once(self):
        """The matching consumer reads exactly the original proxy. A later request re-encodes."""
        self.invoke(True)
        self.invoke()
        self.assertIn("--consume", self.requests[-1][0])
        self.assertEqual(self.encode.call_count, 1)
        self.assertFalse(self.worker.proxies.entries)
        self.assertEqual(list(self.root.iterdir()), [self.source])
        self.invoke()
        self.assertEqual(self.encode.call_count, 2)

    def test_changed_input(self):
        """Reject stale tracks even if retaining the MP4 was disabled."""
        for flag in ("0", "1"):
            with patch.dict(os.environ, AG_MEDIA_ASD_PROXY=flag):
                self.invoke(True)
                self.source.write_bytes(self.source.read_bytes() + b"new")
                self.invoke()
                self.assertNotIn("--consume", self.requests[-1][0])
                self.assertEqual(self.requests[-1][1], self.source.read_bytes())
                self.assertFalse(self.worker.prepared)

    def test_race_during_scan(self):
        """A source replacement between encoding and preparation invalidates child ownership."""
        def change(args, timeout):
            """Replace the source while the worker is busy."""
            self.source.write_bytes(b"another source")
            return {"prepared": "0-1000"}

        self.worker.request = change
        with self.assertRaises(ValueError):
            self.invoke(True)
        self.assertFalse(self.worker.prepared)
        self.assertFalse(self.worker.proxies.entries)

    def test_missing_clip(self):
        """An evicted proxy can be rebuilt if the scan still belongs to this input."""
        self.invoke(True)
        entry, = self.worker.proxies.entries.values()
        entry[1].unlink()
        self.invoke()
        self.assertIn("--consume", self.requests[-1][0])
        self.assertEqual(self.encode.call_count, 2)

    def test_locked_proxy(self):
        """Failed file cleanup cannot hide a successful transfer or break a cache miss."""
        for available in (False, True):
            window = (str(self.source),)
            clip = self.root / "proxy"
            if available:
                clip.write_bytes(b"proxy")
            key = activity_proxies.signature(clip) if available else None
            cleanup = MagicMock()
            cleanup.__exit__.side_effect = PermissionError()
            self.worker.proxies.entries[window] = activity_proxies.signature(self.source), clip, key, cleanup
            target = self.root / "used"
            self.assertEqual(self.worker.proxies.take(window, target), available)
            self.assertEqual(target.exists(), available)

    def test_cleanup_failure(self):
        """A locked file must not block child termination, stream shutdown or other cleanup."""
        process = self.worker.process = MagicMock()
        process.poll.return_value = None
        good, locked = MagicMock(), MagicMock()
        locked.close.side_effect = PermissionError()
        self.worker.proxies.entries.update(first=(good,), second=(locked,))
        with patch.object(self.worker.reader, "shutdown", wraps=self.worker.reader.shutdown) as shutdown:
            self.worker.__exit__(None, None, None)
            shutdown.assert_called_once()
        process.kill.assert_called_once()
        process.wait.assert_called_once()
        good.close.assert_called_once()


class StartupTests(unittest.TestCase):
    """Check cancellation, fallback and safe parallel dispatch."""

    def setUp(self):
        """Keep simulated Matplotlib assets within a private cache."""
        self.cache = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, MPLCONFIGDIR=self.cache))

    def test_atomic_index(self):
        """Publishing keeps another worker's index intact and ignores incomplete lock files."""
        root = Path(self.cache)
        scratch = root / "ag-font-test"
        scratch.mkdir()
        (scratch / "fontlist-v3.json.matplotlib-lock").touch()
        self.assertFalse(activity_startup.publish_fonts(scratch))
        (scratch / "fontlist-v3.json").write_text('{"ttflist":')
        self.assertFalse(activity_startup.publish_fonts(scratch))
        (scratch / "fontlist-v3.json").write_text('{"ttflist": []}')
        self.assertTrue(activity_startup.publish_fonts(scratch))
        (scratch / "fontlist-v3.json").unlink()
        (scratch / "fontlist-v3.json").write_text('{"ttflist": [1]}')
        self.assertTrue(activity_startup.publish_fonts(scratch))
        self.assertEqual((root / "fontlist-v3.json").read_text(), '{"ttflist": []}')
        self.assertFalse((root / "fontlist-v3.json.matplotlib-lock").exists())

    def test_warm_cache(self):
        """A matching warm workspace must not spawn another font scan."""
        with TemporaryDirectory() as root, patch.dict(os.environ, AG_MEDIA_PILOT="1", AG_MEDIA_ASD_FONTS="1",
                                                     VOICE_CLOTHING_PROFILE="1", MPLCONFIGDIR=root):
            path = Path(root)
            for name in ("matplotlib/font_manager.py", "mediapipe/tasks/python/vision/drawing_utils.py"):
                (path / name).parent.mkdir(parents=True)
                (path / name).write_text("import matplotlib.pyplot")
            with patch.object(activity_startup, "runtime_path", return_value=path), \
                    patch.object(activity_startup, "runtime_ready", return_value=True):
                self.assertTrue(activity_startup.needs_fonts())
                (path / "fontlist-v42.json").touch()
                self.assertFalse(activity_startup.needs_fonts())

    def test_cold_cleanup(self):
        """Timeout or early exit must retire the speculative child and release its slot."""
        child = MagicMock()
        child.poll.return_value = None
        with patch.object(activity_startup, "needs_fonts", return_value=True), \
                patch.object(activity_startup.subprocess, "Popen", return_value=child) as create:
            with activity_startup.prime_fonts(), activity_startup.prime_fonts():
                self.assertIs(activity_startup._CURRENT.get(), child)
                scratch = Path(create.call_args.kwargs["env"]["MPLCONFIGDIR"])
                (scratch / "fontlist-v3.json").write_text("truncated")
            self.assertFalse(scratch.exists())
            self.assertFalse((Path(self.cache) / "fontlist-v3.json").exists())
            create.assert_called_once()
            child.kill.assert_called_once()
            child.wait.assert_called_once()
            self.assertIsNone(activity_startup._CURRENT.get())

    def test_missing_process(self):
        """Unavailable optional runtimes must not prevent normal video processing."""
        with patch.object(activity_startup, "needs_fonts", return_value=True), \
                patch.object(activity_startup.subprocess, "Popen", side_effect=OSError()), \
                activity_startup.prime_fonts():
            activity_startup.join_font_scan()
            self.assertIsNone(activity_startup._CURRENT.get())

    def test_lanes_run_ahead(self):
        """The second lane can finish its next item while the first one is still scoring."""
        seen = Event()

        def measure(index, worker):
            """Create a dependency on the second wave while retaining output order."""
            if index == 0:
                self.assertTrue(seen.wait(3))
            if index == 3:
                seen.set()
            return index

        with patch.dict(os.environ, AG_MEDIA_PILOT="1", AG_MEDIA_ASD_LOOKAHEAD="1"), \
                patch.object(activity_window_pool, "activity_lanes", return_value=2):
            values = list(activity_window_pool.ordered_windows(range(7), ["unused"], [], measure))
        self.assertEqual(values, list(range(7)))
