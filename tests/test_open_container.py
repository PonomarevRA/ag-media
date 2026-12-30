"""Exercise the public Studio planner, its workspace switch and the SDK boundary."""
from contextlib import closing
from http.client import HTTPConnection
import importlib.util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from voice_studio import ag_container, graph_service as graph, service_pool
from voice_studio.app import container_settings as settings
from voice_studio.app.server import Handler, StudioServer
from voice_studio.core import container_sdk

ROOT = Path(__file__).resolve().parents[1]
GRAPH = [[2, 512, 1], [[[], [1, 256, 1], 3], [[], [1, 256, 0], 4], [[0, 1], [1, 0, 0], 1]]]


class OpenContainerTests(unittest.TestCase):
    """Never touch the user's workspace or consult an installed SDK."""

    def setUp(self):
        """Bind one isolated planner and memory ledger per case."""
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, AG_MEMORY_BUDGET_DIR=str(self.root), clear=True))
        self.enterContext(patch.object(graph, "sdk_root", return_value=None))
        self.enterContext(patch.object(graph, "command", side_effect=AssertionError("Docker")))
        self.planner = self.enterContext(closing(graph.Planner()))
        self.enterContext(patch.object(graph, "PLANNER", self.planner))
        self.addCleanup(container_sdk.sdk_root.cache_clear)
        settings.configure(self.root)

    def test_default_reuse_shutdown_restart(self):
        """Send real graphs, re-use the process and close it on opt-out."""
        self.assertEqual(settings.read(), {"enabled": True, "backend": "open"})
        self.assertIsNone(self.planner.child)
        self.assertEqual(self.planner.plan(GRAPH), ([0, 0, 4], "ag-container-open"))
        child = self.planner.child
        self.assertEqual(self.planner.plan(GRAPH), ([0, 0, 4], "ag-container-open-cache"))
        fewer = [[1, 512, 1], GRAPH[1]]
        self.assertEqual(self.planner.plan(fewer), (graph.schedule(fewer), "ag-container-open"))
        self.assertIs(self.planner.child, child)
        settings.update(self.root, b'{"enabled":false}')
        self.assertIsNotNone(child.poll())
        self.assertFalse(self.planner.verified)
        settings.configure(self.root)
        self.assertEqual(self.planner.plan(GRAPH), ([0, 0, 4], "local"))
        self.assertIsNone(self.planner.child)
        settings.update(self.root, b'{"enabled":true}')
        settings.configure(self.root)
        self.assertEqual(self.planner.plan(GRAPH)[1], "ag-container-open")

    def test_restart_after_worker_exit(self):
        """Do not pass a stale cache hit off as a running service."""
        self.planner.plan(GRAPH)
        child = self.planner.child
        child.kill()
        child.wait(timeout=5)
        self.assertEqual(self.planner.plan(GRAPH)[1], "ag-container-open")
        self.assertIsNot(self.planner.child, child)

    def test_blocking_pipe_transport(self):
        """Exercise the Windows pipe protocol against a real interpreter on every OS."""
        with ag_container.spawn() as child:
            payload = json.dumps(GRAPH).encode() + b"\n"
            self.assertEqual(ag_container.windows_exchange(child, payload, monotonic() + 5), [0, 0, 4])

    def test_fallback_and_forced_backend(self):
        """Refuse invalid schedules and continue locally until the cooldown expires."""
        with patch.object(self.planner, "_request", return_value=([0, 0, 1], 1, True)) as call:
            self.assertEqual(self.planner.plan(GRAPH), ([0, 0, 4], "local"))
            self.assertEqual(settings.read(), {"enabled": True, "backend": "local"})
            self.planner.plan(GRAPH)
            call.assert_called_once()
        os.environ.update(AG_MEDIA_GRAPH_BACKEND="resident", AG_MEDIA_WHISPER_BATCH="1", AG_MEDIA_PILOT="1")
        settings.update(self.root, b'{"enabled":false}')
        self.assertEqual(graph.select_backend(), "local")
        self.assertFalse(service_pool.enabled("whisper"))
        self.assertIsNone(container_sdk.sdk_root())
        self.assertIsNone(container_sdk.worker_path({"AG_CONTAINER_SDK": str(ROOT)}, "adaptive"))

    def test_bad_file_and_failed_save(self):
        """Unreadable preferences do not silently enable a feature or break startup."""
        (self.root / "ag-container.json").write_bytes(b"{")
        settings.configure(self.root)
        self.assertFalse(settings.read()["enabled"])
        with patch.object(Path, "replace", side_effect=PermissionError), self.assertRaises(PermissionError):
            settings.update(self.root, b'{"enabled":true}')
        self.assertFalse(settings.read()["enabled"])
        self.assertEqual(list(self.root.iterdir()), [self.root / "ag-container.json"])

    def test_api(self):
        """Keep writes same-origin, bounded, and boolean-only."""
        server = self.enterContext(StudioServer(("127.0.0.1", 0), Handler))
        server.studio = SimpleNamespace(root=self.root)
        thread = Thread(target=server.serve_forever, args=(.025,), daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)
        origin = f"http://127.0.0.1:{server.server_port}"

        def send(body=None, source=origin, mime="application/json"):
            """Return the status and JSON sent by the real loopback route."""
            with closing(HTTPConnection("127.0.0.1", server.server_port, timeout=4)) as connection:
                headers = {"Origin": source, "X-Voice-Studio": "1", "Content-Type": mime}
                connection.request("GET" if body is None else "POST", "/api/ag-container", body, headers)
                reply = connection.getresponse()
                return reply.status, json.load(reply)

        self.assertEqual(send(), (200, {"enabled": True, "backend": "open"}))
        off = b'{"enabled":false}'
        self.assertEqual(send(off, "https://example.invalid")[0], 403)
        self.assertEqual(send(off, mime="text/plain")[0], 415)
        for invalid in [b'1', b'[]', b'{"enabled":0}', b'{"enabled":true,"enabled":false}',
                        b'{"enabled":false,"command":"test"}', b" " * 129]:
            self.assertEqual(send(invalid)[0], 400)
        self.assertTrue(send()[1]["enabled"])
        self.assertEqual(send(off), (200, {"enabled": False, "backend": "local"}))

    def test_public_package(self):
        """Ship only the approved workers even on a builder with a private wheel."""
        spec = importlib.util.spec_from_file_location("build_native", ROOT / "packaging/build_native.py")
        build = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(build)
        with patch.dict(os.environ, GITHUB_ACTIONS="true", AG_MEDIA_BUNDLE_SDK_WHEEL="/missing.whl"):
            folder = self.root / "package"
            build.copy_sources(ROOT, folder)
        self.assertFalse((folder / "voice_studio/vendor/ag_temporal").exists())
        self.assertFalse(any(folder.rglob("*.whl")))
        self.assertTrue((folder / "voice_studio/vision/ocr_reuse.py").is_file())
        package = folder / "ag_container"
        names = {"adaptive", "adaptive_regions", "buffer_pool", "critical_path", "decoder_slots",
                 "frame_pages", "launch", "overlap_budget", "stream_budget", "tensor_store"}
        if os.name == "posix":
            names.update({"resident", "resident_batch", "observed"})
        expected = {name + ".py" for name in names} | {"__init__.py", "VERSION"}
        self.assertEqual({path.name for path in package.iterdir()}, expected)
        self.assertEqual((package / "VERSION").read_text().strip(), "0.3.1")
        self.assertTrue((folder / "voice_studio/ag_container.py").is_file())
        self.assertTrue((folder / "voice_studio/app/container_settings.py").is_file())

    def test_modified_worker_rejected(self):
        """Stop before executing the probe if one allowed source was replaced."""
        spec = importlib.util.spec_from_file_location("build_native", ROOT / "packaging/build_native.py")
        build = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(build)
        source = self.root / "input"
        (source / "packaging").mkdir(parents=True)
        (source / "workers/ag_container").mkdir(parents=True)
        manifest = {"version": "0.3.1", "sha256": {"launch": "0" * 64}}
        (source / "packaging/container-runtime.json").write_text(json.dumps(manifest))
        (source / "workers/ag_container/launch.py").write_text("raise AssertionError")
        with self.assertRaisesRegex(ValueError, "Unexpected AG Container module launch"):
            build.bundle_workers(source, self.root)
