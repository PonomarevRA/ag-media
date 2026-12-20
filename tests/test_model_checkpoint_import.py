"""Install checkpoints into temporary registries, with network access only by explicit opt-in."""

import errno
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import traceback
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request

from voice_studio.mod_runtime import execution_scope, model_resource
from voice_studio.mods import ModError, ModExecutionError, ModRegistry
from voice_studio.mods.model_install import ONNX_CAPABILITIES, install_model
from voice_studio.mods.model_source import _HubRedirect

ONNX = b"\x08\x09fixture"
DIGEST = sha256(ONNX).hexdigest()
HUB = {"repo": "owner/detector", "filename": "files/weights.onnx", "sha256": DIGEST}
OPENER = "voice_studio.mods.model_source.build_opener"


def response(data=ONNX, size=None):
    """Provide an HTTP response with optional, independently controlled Content-Length."""
    stream = BytesIO(data)
    stream.status = 200
    stream.headers = {} if size is None else {"Content-Length": str(size)}
    return stream


class ModelInstallTests(unittest.TestCase):
    """Exercise the install boundary through real activation, selection and subprocesses."""

    def setUp(self):
        """Keep all packages, state and upstream files outside application data."""
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name).resolve()
        self.registry = ModRegistry(self.root / "mods")
        self.source = self.root / "мой файл.onnx"
        self.source.write_bytes(ONNX)

    def install(self, **args):
        """Use a stable ID to check publication, duplicate handling and rollback."""
        return install_model(self.registry, id="fixture", capability="vision.objects", **args)

    def assert_clean(self):
        """A failed import must permit immediate retry without removing stale data."""
        self.assertEqual(self.registry.catalog()["mods"], [])
        self.assertEqual(self.registry.catalog()["revision"], 0)
        self.assertFalse((self.registry.data_dir / "weights" / "fixture").exists())
        self.assertFalse(list(self.registry.data_dir.glob(".import-*")))

    def test_isolated_artifact_and_opt_in_worker(self):
        """Activate the exact package and resolve the copy through the native loader boundary."""
        result = self.install(path=str(self.source))
        self.source.unlink()
        self.assertEqual(result["sha256"], DIGEST)
        self.assertEqual(result["bytes"], len(ONNX))
        catalog = self.registry.catalog()
        self.assertFalse(catalog["mods"][0]["enabled"])
        self.assertEqual(catalog["revision"], 1)
        self.assertEqual(catalog["selections"], {})
        with self.assertRaises(ModError):
            self.registry.select("vision.objects", "fixture")
        self.registry.enable("fixture", result["fingerprint"])
        self.registry.select("vision.objects", "fixture", model_id=self.source.name)
        snapshot = self.registry.snapshot_from_wire(self.registry.snapshot().to_wire())
        with execution_scope(snapshot), patch("voice_studio.mod_runtime.RESOURCE_CACHE", {}):
            path = model_resource("vision.objects", "builtin.nanodet", self.source)
            self.assertEqual(path.read_bytes(), ONNX)
            self.assertNotIn(self.registry.directory, path.parents)
            path.write_bytes(b"\x08tampered")
            with self.assertRaisesRegex(ModExecutionError, "SHA-256"):
                model_resource("vision.objects", "builtin.nanodet", self.source)
        with self.assertRaisesRegex(ModExecutionError, "SHA-256"):
            snapshot.invoke("vision.objects", {})
        path.unlink()
        self.assertEqual(self.registry.catalog()["mods"][0]["status"], "missing-requirements")

    @unittest.skipUnless(os.name == "posix", "Fixture CLI uses a shell shebang")
    def test_whisper_cli_uses_private_copy(self):
        """An isolated worker must pass the correct -m argument to the installed CLI."""
        source = self.root / "ggml-test.bin"
        source.write_bytes(b"lmggfixture")
        item = install_model(self.registry, id="speech", capability="speech.asr", path=source)
        source.unlink()
        cli = self.root / "whisper-cli"
        cli.write_text("""#!/bin/sh
set -eu
test "$1" = "-m"
test "$(cat "$2")" = "lmggfixture"
while [ "$1" != "-of" ]; do shift; done
echo '{"transcription":[]}' > "$2.json"
""")
        cli.chmod(0o700)
        self.registry.enable("speech", item["fingerprint"])
        self.registry.select("speech.asr", "speech")
        with patch.dict(os.environ, VOICE_WHISPER_CLI=str(cli)):
            result = self.registry.snapshot().invoke("speech.asr", {"jobs": [[str(self.source), None]]})
        self.assertEqual(result, [{"transcription": []}])

    def test_onnx_exports_have_valid_resource_contracts(self):
        """Keep installation capabilities aligned with declared host contracts."""
        for cap in ONNX_CAPABILITIES:
            with self.subTest(cap=cap):
                install_model(self.registry, id=cap, capability=cap, path=self.source)
        self.assertEqual(len(self.registry.catalog()["mods"]), len(ONNX_CAPABILITIES))

    def test_pinned_public_hub_download(self):
        """Verify one fixed-origin file request, checksum and source attribution."""
        with patch(OPENER) as builder:
            download = builder.return_value.open
            download.return_value = response(size=len(ONNX))
            result = self.install(**HUB, revision="v1")
        url = "https://huggingface.co/owner/detector/resolve/v1/files/weights.onnx"
        download.assert_called_once_with(url, timeout=45)
        self.assertEqual(result["sha256"], DIGEST)
        self.assertEqual(self.registry.catalog()["mods"][0]["manifest"]["provenance"]["source"], url)

    @unittest.skipUnless(os.environ.get("AG_MEDIA_TEST_HF_DOWNLOAD") == "1", "Requires Hugging Face access")
    def test_live_yunet_import(self):
        """Follow real Hub redirects and verify the disabled copy without executing downloaded code."""
        digest = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
        size = 232_589
        with patch("voice_studio.mods.model_source.MAX_BYTES", size):
            item = install_model(
                self.registry, id="opencv.yunet-2023mar", capability="vision.faces",
                repo="opencv/face_detection_yunet", revision="3cc26e7f1014a5ee5d74a42acee58bafc9d0a310",
                filename="face_detection_yunet_2023mar.onnx", sha256=digest,
            )
        data = (self.registry.data_dir / "weights" / item["id"] / "model.onnx").read_bytes()
        self.assertEqual((len(data), sha256(data).hexdigest()), (size, digest))
        self.assertEqual((item["bytes"], item["sha256"]), (size, digest))
        catalog = self.registry.catalog()
        self.assertFalse(catalog["mods"][0]["enabled"])
        self.assertEqual(catalog["selections"], {})

    def test_invalid_requests_never_call_hub(self):
        """Reject traversal, source ambiguity, wrong loaders, missing pins and reserved IDs."""
        invalid = [{"repo": "https://host/foo"}, {"filename": "../evil.onnx"}, {"revision": "v1?x"},
                   {"filename": "data%2fother.onnx"}, {"filename": "code.py"}, {"sha256": None},
                   {"sha256": "abc"}, {"path": self.source}, {"revision": []}]
        with patch(OPENER) as builder:
            for changes in invalid:
                with self.subTest(changes=changes), self.assertRaises(ModError):
                    self.install(**{**HUB, **changes})
            for mod_id, cap in [("../fixture", "vision.objects"), ("builtin.x", "vision.faces"),
                                ("valid", "vision.ocr"), ("valid", "speech.asr")]:
                with self.assertRaises(ModError):
                    install_model(self.registry, id=mod_id, capability=cap, **HUB)
            builder.assert_not_called()
        self.assert_clean()

    def test_redirect_policy(self):
        """Refuse cross-host, downgraded and userinfo-bearing redirects before following them."""
        request = Request("https://huggingface.co/model")
        redirect = _HubRedirect()
        for url in ["https://example.org/a", "http://huggingface.co/b", f"https://evil@{request.host}/x"]:
            with self.assertRaises(ModError):
                redirect.redirect_request(request, None, 302, "", {}, url)
        for host in ("cas-bridge.xethub.hf.co", "us.aws.cdn.hf.co"):
            allowed = f"https://{host}/x?signature=fixture"
            self.assertEqual(redirect.redirect_request(request, None, 302, "", {}, allowed).full_url, allowed)

    def test_transfer_failures_leave_no_files(self):
        """Exercise byte limits with and without declared length, truncation and checksum errors."""
        with patch(OPENER) as builder, patch("voice_studio.mods.model_source.MAX_BYTES", len(ONNX)):
            for stream in [response(b""), response(b"bad"), response(b"\x08wrong"), response(ONNX + b"x"),
                           response(size=1), response(size=len(ONNX) + 1)]:
                builder.return_value.open.return_value = stream
                with self.assertRaises(ModError):
                    self.install(**HUB)
                self.assert_clean()

    def test_http_failure_closes_response_and_allows_retry(self):
        """Report the HTTP status without exposing signed URLs or retaining response bodies."""
        with patch(OPENER) as builder:
            download = builder.return_value.open
            for code in (403, 404, 429, 503):
                with self.subTest(code=code):
                    body = BytesIO(b"private response")
                    url = "https://us.aws.cdn.hf.co/file?signature=private"
                    download.side_effect = HTTPError(url, code, f"Cannot get {url}", {}, body)
                    with self.assertRaisesRegex(ModError, f"HTTP {code}") as failure:
                        self.install(**HUB)
                    self.assertTrue(body.closed)
                    self.assertNotIn("signature=", "".join(traceback.format_exception(failure.exception)))
                    self.assert_clean()
            download.side_effect = None
            download.return_value = response()
            self.assertFalse(self.install(**HUB)["enabled"])

    def test_download_out_of_disk_space(self):
        """Distinguish local storage exhaustion from network errors and discard staging."""
        original_open = Path.open

        def full_disk(path, mode="r", *args, **kwargs):
            """Return the real stream for reads and raise ENOSPC for exclusive creates."""
            if mode == "xb":
                raise OSError(errno.ENOSPC, "disk full")
            return original_open(path, mode, *args, **kwargs)

        with patch(OPENER) as builder:
            stream = response()
            builder.return_value.open.return_value = stream
            with patch.object(Path, "open", full_disk):
                with self.assertRaisesRegex(ModError, "Not enough disk space"):
                    self.install(**HUB)
            self.assertTrue(stream.closed)
            self.assert_clean()

    def test_interrupted_download_cleans_up(self):
        """Clean up streamed data on a deadline, network failure or caller interruption."""
        for error in (TimeoutError(), KeyboardInterrupt()):
            with patch(OPENER) as builder:
                stream = response()
                stream.read1 = unittest.mock.Mock(side_effect=[ONNX, error])
                builder.return_value.open.return_value = stream
                expected = ModError if isinstance(error, TimeoutError) else KeyboardInterrupt
                with self.assertRaises(expected):
                    self.install(**HUB)
                self.assertTrue(stream.closed)
                self.assert_clean()
        with patch(OPENER) as builder, patch("voice_studio.mods.model_source.monotonic", side_effect=[0, 3601]):
            builder.return_value.open.return_value = response()
            with self.assertRaisesRegex(ModError, "one hour"):
                self.install(**HUB)
        self.assert_clean()

    def test_no_shadowing_symlinks_or_overwrite(self):
        """Protect existing models, even if an attacker substituted a storage symlink."""
        link = self.root / "link.onnx"
        link.symlink_to(self.source)
        for path in [link, self.root, "relative.onnx", self.root / ".." / self.root.name / self.source.name]:
            with self.assertRaises(ModError):
                self.install(path=path)
        self.registry.data_dir.mkdir(exist_ok=True)
        weights = self.registry.data_dir / "weights"
        weights.symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(ModError):
            self.install(path=self.source)
        weights.unlink()
        self.install(path=self.source)
        self.source.write_bytes(b"\x08different")
        with self.assertRaises(ModError):
            self.install(path=self.source)
        self.assertEqual((weights / "fixture" / "model.onnx").read_bytes(), ONNX)
        self.assertEqual(self.registry.catalog()["revision"], 1)

    def test_state_commit_failure_rolls_back_both_moves(self):
        """Unwind publication if the state store cannot record the catalog revision."""
        with patch.object(self.registry.store, "_write", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(ModError, "disk full"):
                self.install(path=self.source)
        self.assert_clean()
        self.install(path=self.source)
