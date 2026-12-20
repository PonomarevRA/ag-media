"""Verify isolated checkpoint imports, progress polling, and single-process admission."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch

from voice_studio.mod_api import mod_operation
from voice_studio.mods import ModError, ModRegistry
from voice_studio.mods.import_progress import ImportProgress
from voice_studio.mods.model_source import _CHUNK

IDLE = {"active": False, "id": None, "received": 0, "total": None}
OPENER = "voice_studio.mods.model_source.build_opener"


class ImportProgressTests(unittest.TestCase):
    """Exercise the actual service and registry with controlled local and HTTP streams."""

    def setUp(self):
        """Route mod operations to a disposable registry for every test."""
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.registry = ModRegistry(self.root / "mods")
        self.enterContext(patch("voice_studio.mod_api.registry", return_value=self.registry))
        self.progress = ImportProgress()
        self.path = self.root / "private-name.onnx"
        self.path.write_bytes(b"\x08fixture")
        self.local = {"id": "local", "capability": "vision.faces", "path": str(self.path)}

    def hub(self, payload, headers):
        """Return the request and stream for a pinned remote fixture with optional length."""
        stream = BytesIO(payload)
        stream.status = 200
        stream.headers = headers
        builder = self.enterContext(patch(OPENER))
        builder.return_value.open.return_value = stream
        request = {"id": "hub", "capability": "vision.faces", "repo": "example/yunet",
                   "filename": "private-name.onnx", "sha256": sha256(payload).hexdigest()}
        return request, stream

    def test_local_copy_reports_written_bytes_and_final_partial_chunk(self):
        """Include the declared size before copying, then report the exact final byte count."""
        self.path.write_bytes(b"\x08" + bytes(_CHUNK))
        total = self.path.stat().st_size
        progress = Mock()
        result = mod_operation("install", self.local, progress=progress)
        self.assertEqual([event.args for event in progress.call_args_list],
                         [(0, total), (_CHUNK, total), (total, total)])
        self.assertEqual(result["bytes"], total)
        self.assertFalse(result["enabled"])

    def test_unknown_length_and_small_reads(self):
        """Coalesce tiny reads, reporting a slow transfer without inventing a total."""
        request, stream = self.hub(b"\x08abc", {})
        stream.read1 = Mock(side_effect=[b"\x08", b"a", b"b", b"c", b""])
        progress = Mock()
        with patch("voice_studio.mods.model_source.monotonic", side_effect=[0, .01, .02, .3, .31]):
            mod_operation("install", request, progress=progress)
        self.assertEqual([event.args for event in progress.call_args_list],
                         [(0, None), (3, None), (4, None)])

    def test_concurrent_requests_do_not_replace_active_import(self):
        """Poll while bytes are streaming and reject competing interactive and direct calls."""
        payload = b"\x08" + bytes(_CHUNK)
        request, stream = self.hub(payload, {"Content-Length": str(len(payload))})
        paused, resume = Event(), Event()
        read = stream.read1

        def pause_after_chunk(limit):
            """Block the second read so that polling observes the first transferred chunk."""
            if stream.tell() == _CHUNK:
                paused.set()
                self.assertTrue(resume.wait(5))
            return read(limit)

        stream.read1 = pause_after_chunk
        self.assertEqual(self.progress.read(), IDLE)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(self.progress.run, request)
            try:
                self.assertTrue(paused.wait(5))
                expected = {"active": True, "id": "hub", "received": _CHUNK, "total": len(payload)}
                self.assertEqual(self.progress.read(), expected)
                self.progress.read().clear()
                for runner in (self.progress, ImportProgress()):
                    with self.assertRaisesRegex(ModError, "already running"):
                        runner.run(self.local)
                with self.assertRaisesRegex(ModError, "already running"):
                    mod_operation("install", self.local)
                self.assertEqual(self.progress.read(), expected)
            finally:
                resume.set()
            result = future.result(timeout=5)
        self.assertEqual(result["sha256"], request["sha256"])
        self.assertEqual(self.progress.read(), IDLE)

    def test_reject_untrusted_progress_and_retry_after_interruption(self):
        """Disallow request callbacks and release both locks after a failed transfer."""
        injected = Mock()
        for data in (None, {"id": "/private/path"}, {**self.local, "progress": injected}):
            with self.assertRaises(ModError):
                self.progress.run(data)
            self.assertEqual(self.progress.read(), IDLE)
        injected.assert_not_called()
        request, stream = self.hub(b"\x08fixture", {})
        stream.read1 = Mock(side_effect=KeyboardInterrupt())
        with self.assertRaises(KeyboardInterrupt):
            self.progress.run(request)
        self.assertEqual(self.progress.read(), IDLE)
        self.assertFalse(list(self.registry.data_dir.glob(".import-*")))
        result = self.progress.run({**self.local, "id": "hub"})
        self.assertEqual(result["id"], "hub")
        self.assertEqual(self.progress.read(), IDLE)
