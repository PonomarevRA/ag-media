"""Exercise resumable Studio model transfers without contacting external providers."""

from hashlib import sha256
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic, sleep
from unittest import TestCase
from unittest.mock import Mock, patch

from voice_studio.mods import ModError, model_source
from voice_studio.provision import jobs, voice_weights

DATA = b"abcdefghijk"
DIGEST = sha256(DATA).hexdigest()


def response(payload, status=200, **headers):
    """Model the subset of an HTTP response consumed by the pinned installer."""
    stream = BytesIO(payload)
    stream.status = status
    stream.headers = headers
    return stream


class DownloadTests(TestCase):
    def setUp(self):
        """Use a disposable model root and omit only the retry delay."""
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.partial = self.root / "test.part"
        self.enterContext(patch.object(model_source, "sleep"))
        self.enterContext(patch.object(voice_weights, "MODELS_DIR", self.root))

    def test_real_connection_drop(self):
        """After a short HTTP body, ask for exactly the missing suffix over a new socket."""
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                """Send a truncated response followed by a fully specified Range reply."""
                requests.append(self.headers.get("Range"))
                if len(requests) == 1:
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(DATA)))
                    body = DATA[:4]
                else:
                    self.send_response(206)
                    self.send_header("Content-Range", "bytes 4-10/11")
                    body = DATA[4:]
                self.end_headers()
                self.wfile.write(body)

        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}/fixture"
                model_source.fetch_pinned(url, self.partial, len(DATA), DIGEST, None)
            finally:
                server.shutdown()
                thread.join(2)
        self.assertEqual(requests, [None, "bytes=4-"])
        self.assertEqual(self.partial.read_bytes(), DATA)

    def test_preserve_failed_prefix_and_restart_without_range(self):
        """An interrupted unknown-length transfer retains its prefix for the next session."""
        with patch.object(model_source, "build_opener") as builder:
            request = builder.return_value.open
            request.side_effect = [response(DATA[:4]), TimeoutError(), TimeoutError(), TimeoutError()]
            with self.assertRaises(ModError):
                model_source.fetch_pinned("https://hub/model", self.partial, len(DATA), DIGEST, None)
            self.assertEqual(self.partial.read_bytes(), DATA[:4])
            request.side_effect = [response(DATA)]
            model_source.fetch_pinned("https://hub/model", self.partial, len(DATA), DIGEST, None)
            self.assertEqual(request.call_args.args[0].get_header("Range"), "bytes=4-")
        self.assertEqual(self.partial.read_bytes(), DATA)

    def test_bad_range_and_bad_digest_cannot_publish(self):
        """Reject a mismatched byte range before appending and discard a corrupt complete file."""
        self.partial.write_bytes(DATA[:4])
        with patch.object(model_source, "build_opener") as builder:
            request = builder.return_value.open
            request.return_value = response(DATA[4:], 206, **{"Content-Range": "bytes 3-10/11"})
            with self.assertRaisesRegex(ModError, "range"):
                model_source.fetch_pinned("https://hub/model", self.partial, len(DATA), DIGEST, None)
            self.assertEqual(self.partial.read_bytes(), DATA[:4])
            request.return_value = response(b"badfile", 206, **{"Content-Range": "bytes 4-10/11"})
            with self.assertRaisesRegex(ModError, "SHA-256"):
                model_source.fetch_pinned("https://hub/model", self.partial, len(DATA), DIGEST, None)
            self.assertFalse(self.partial.exists())

    def test_failed_open_preserves_existing_target(self):
        """A network retry may never delete a file it did not create."""
        self.partial.write_bytes(b"unrelated")
        with patch.object(model_source, "build_opener") as builder:
            builder.return_value.open.side_effect = [TimeoutError(), response(b"\x08model")]
            with self.assertRaises(ModError):
                model_source.copy_checkpoint("https://hub/model", self.partial, None)
        self.assertEqual(self.partial.read_bytes(), b"unrelated")

    def test_offline_tokenizer_repairs_stale_snapshot(self):
        """Retry offline after an old install left a regular file and a stale link."""
        root = self.root / "commercial"
        folder = root / "s3tokenizer"
        folder.mkdir(parents=True)
        for name in ("config.json", "model.safetensors"):
            (folder / name).write_bytes(DATA)
        revision = voice_weights.REVISIONS["s3tokenizer"][1]
        cache = root / "hub" / "models--mlx-community--S3TokenizerV2"
        snapshot = cache / "snapshots" / revision
        snapshot.mkdir(parents=True)
        old = self.root / "old"
        old.write_bytes(b"previous")
        (snapshot / "config.json").write_bytes(b"stale")
        (snapshot / "model.safetensors").symlink_to(old)
        pins = {name: (len(DATA), DIGEST) for name in ("config.json", "model.safetensors")}
        with patch.dict(voice_weights.FILES, s3tokenizer=pins, chatterbox={}), \
                patch.object(voice_weights, "fetch_pinned") as fetch:
            for _ in range(2):
                voice_weights.install_voice("chatterbox", Mock())
                for name in pins:
                    self.assertTrue((snapshot / name).samefile(folder / name))
            fetch.assert_not_called()
        self.assertEqual((cache / "refs" / "main").read_text(), revision)
        self.assertEqual(old.read_bytes(), b"previous")

    def test_pack_total_and_verified_reuse(self):
        """A failed second asset leaves the first staged and the active model untouched."""
        folder = self.root / "commercial" / "qwen"
        folder.mkdir(parents=True)
        config = folder / "config.json"
        config.write_bytes(b"old")
        pins = {"qwen": {"config.json": (11, DIGEST), "model.safetensors": (11, DIGEST)}}
        reports = []
        with patch.object(voice_weights, "FILES", pins), patch.object(model_source, "build_opener") as builder:
            request = builder.return_value.open
            request.side_effect = [response(DATA), response(b"x" * 11), response(DATA)]
            with self.assertRaisesRegex(ModError, "SHA-256"):
                voice_weights.install_voice("qwen", lambda *args: reports.append(args))
            self.assertEqual(config.read_bytes(), b"old")
            voice_weights.install_voice("qwen", lambda *args: reports.append(args))
            voice_weights.install_voice("qwen", lambda *args: reports.append(args))
            self.assertEqual(request.call_count, 3)
        self.assertEqual(config.read_bytes(), DATA)
        self.assertIn(("transfer", 11, 22, "qwen/model.safetensors"), reports)
        self.assertEqual(reports[-1], ("publishing", 22, 22))

    def test_pause_blocks_publication(self):
        """Pause only the active transfer and release the slot before the next install."""
        started, release, published = Event(), Event(), Event()

        def install(key, group, progress):
            """Suspend just before the publication transition."""
            progress("transfer", 4, 11, "test")
            started.set()
            release.wait(3)
            progress("publishing", 11, 11)
            published.set()

        with patch.object(jobs, "dependency_path", return_value=self.root), \
                patch.object(jobs, "supported", return_value=True), \
                patch.object(jobs, "group_ready", return_value=False), \
                patch.object(jobs, "install_group", side_effect=install):
            service = jobs.ModelInstalls()
            service.start("qwen")
            self.assertTrue(started.wait(2))
            with self.assertRaises(ValueError):
                service.cancel("omnivoice")
            service.cancel("qwen")
            release.set()
            deadline = monotonic() + 3
            while service.inventory()["active"] and monotonic() < deadline:
                sleep(.01)
            report = service.inventory()
            self.assertIsNone(report["active"])
            self.assertTrue(next(row for row in report["items"] if row["id"] == "qwen")["paused"])
            self.assertFalse(published.is_set())

    def test_import_resumes_across_jobs_with_unknown_total(self):
        """A connection lost inside the header can resume after a complete installer restart."""
        from voice_studio.mods import ModRegistry
        from voice_studio.mods.model_install import install_model
        payload = b"lmggweight"
        params = dict(id="fixture", capability="speech.asr", repo="owner/model", filename="model.bin",
                      sha256=sha256(payload).hexdigest())
        stream = response(b"")
        stream.read1 = Mock(side_effect=[b"lm", TimeoutError()])
        reg = ModRegistry(self.root / "mods")
        cache = reg.data_dir / ".hub-transfer"
        with patch.object(model_source, "build_opener") as builder:
            request = builder.return_value.open
            request.side_effect = [stream, TimeoutError(), TimeoutError(), TimeoutError()]
            with self.assertRaises(ModError):
                install_model(reg, **params)
            self.assertEqual(next(cache.glob("*.part")).read_bytes(), b"lm")
            self.assertFalse((reg.data_dir / "weights/fixture").exists())
            request.side_effect = [response(payload[2:], 206, **{"Content-Range": "bytes 2-9/10"})]
            item = install_model(ModRegistry(self.root / "mods"), **params)
            self.assertEqual(request.call_args.args[0].get_header("Range"), "bytes=2-")
            self.assertEqual(item["sha256"], params["sha256"])
            self.assertFalse(list(cache.glob("*.part")))

    def test_import_slot_never_mixes_sources_or_follows_links(self):
        """A second URL discards a stale prefix. A symlink or busy cache cannot be resumed."""
        from voice_studio.core.workspace_lock import workspace_lock
        cache = self.root / "cache"
        target = self.root / "target.onnx"
        source = "https://huggingface.co/fixture"
        payload = b"\x08model"
        digest = sha256(payload).hexdigest()
        cache.mkdir()
        stale = cache / ("c" * 64 + ".part")
        stale.write_bytes(payload[:2])
        identity = sha256((source + "\0" + digest).encode()).hexdigest()
        partial = cache / (identity + ".part")
        other = self.root / "unrelated"
        other.write_bytes(b"unrelated")
        partial.symlink_to(other)
        with patch.object(model_source, "build_opener") as builder:
            with workspace_lock(cache), self.assertRaises(BlockingIOError):
                model_source.resume_import(source, target, digest, cache, None)
            with self.assertRaises(ModError):
                model_source.resume_import(source, target, digest, cache, None)
            self.assertEqual(other.read_bytes(), b"unrelated")
            self.assertFalse(stale.exists())
            builder.assert_not_called()
            partial.unlink()
            partial.write_bytes(b"not ONNX")
            with self.assertRaisesRegex(ModError, "header"):
                model_source.resume_import(source, target, digest, cache, None)
            self.assertFalse(partial.exists())
            builder.return_value.open.return_value = response(payload)
            model_source.resume_import(source, target, digest, cache, None)
            builder.return_value.open.assert_called_once_with(source, timeout=45)
