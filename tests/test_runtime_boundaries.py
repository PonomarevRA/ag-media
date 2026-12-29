"""Protect the optional SDK boundary and the import direction of reusable Studio components."""
import ast
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
import unittest
from unittest.mock import patch

from voice_studio.core import container_sdk, media_source

PACKAGE = Path(__file__).resolve().parents[1] / "voice_studio"


def studio_imports(name):
    """Read local and top-level import statements without initializing any workers."""
    path = PACKAGE / (name.replace(".", "/") + ".py")
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                prefix = name.split(".")[:-node.level]
            else:
                prefix = []
            if node.module:
                prefix.append(node.module)
            for alias in node.names:
                if node.level:
                    yield ".".join(["voice_studio", *prefix, alias.name])
                else:
                    yield ".".join([*prefix, alias.name])


class ImportBoundaryTests(unittest.TestCase):
    """Low-level utilities must stay usable without their former callers."""

    def test_no_reverse_imports(self):
        """Include function-local imports so a lazy import cannot recreate the old cycle."""
        limits = {
            "provision.assets": ("speech", "vision", "inference_pilot"),
            "core.model_artifacts": ("speech", "vision", "provision", "inference_pilot"),
            "core.media_source": ("graph", "speech", "app"),
            "core.service_endpoints": ("service_pool", "inference_queue", "inference_pilot"),
            "core.container_sdk": ("graph_resident", "inference_queue", "service_pool"),
            "core.synthesis_launch": ("graph_resident",),
            "audio.capture_filters": ("app",),
            "app.capture_isolation": ("app.screen_capture",),
            "speech.media_transcript": ("graph.media_graph_ingest",),
            "inference_queue": ("service_pool", "graph_resident"),
        }
        for module in ("graph.media_stage_cache", "vision.early_activity", "vision.frame_changes",
                       "vision.geometry_track", "vision.track_clarity", "vision.scene.decoding",
                       "vision.scene.mosaics", "vision.scene.change_evidence", "vision.scene.objects",
                       "vision.scene.primary_ocr", "vision.scene.screens", "vision.scene.worker_scope"):
            limits[module] = ("vision.video_scene",)
        for group in ("analysis", "assets", "dubbing", "models", "recordings"):
            limits["app.http_" + group] = ("app.server",)
        for module, blocked in limits.items():
            with self.subTest(module=module):
                for reference in studio_imports(module):
                    for dependency in blocked:
                        prefix = "voice_studio." + dependency
                        if reference == prefix or reference.startswith(prefix + "."):
                            self.fail(f"{module} depends on {reference}")

    def test_calibration_and_provisioning_agree_on_weight_files(self):
        """The speech worker takes files in protocol order. Depth has a fixed byte count."""
        from voice_studio.core import model_artifacts
        from voice_studio.provision import assets

        expected = tuple(f"gigaam-v4/{name}" for name in model_artifacts.GIGAAM_FILES)
        self.assertEqual(tuple(asset.name for asset in assets.GIGAAM), expected)
        for asset in assets.GIGAAM:
            self.assertEqual(asset.url.rsplit("/", 1)[1], Path(asset.name).name)
        depth, = assets.DEPTH_ANYTHING
        self.assertEqual(depth.name, "/".join(model_artifacts.DEPTH_PARTS))
        self.assertEqual(depth.size, model_artifacts.DEPTH_BYTES)
        self.assertEqual(depth.sha, model_artifacts.DEPTH_SHA256)

    def test_graph_exports_keep_source_contract(self):
        """Existing clients see exactly the shared probe and the same playback windows."""
        from voice_studio.graph import media_graph_ingest as graph
        from voice_studio.speech import media_transcript

        self.assertIs(graph.probe_source, media_source.probe_source)
        self.assertEqual(media_transcript.FORMATS, media_source.FORMATS)
        self.assertEqual(graph.input_window("clip", 1250, 3250),
                         [*media_source.LOCAL_FORMATS, "-ss", "1.250", "-t", "2.000", "-i", "clip"])


class OptionalSdkTests(unittest.TestCase):
    """Exercise resolution in isolation from any installed SDK or cached device profile."""

    def setUp(self):
        """Clear only the directory discovery cache around each independent environment."""
        container_sdk.sdk_root.cache_clear()
        self.addCleanup(container_sdk.sdk_root.cache_clear)
        self.base = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.bundled = self.base / "studio"
        self.external = self.base / "sdk"
        self.enterContext(patch.object(container_sdk, "STUDIO", self.bundled))
        self.enterContext(patch.dict(os.environ, AG_CONTAINER_SDK=str(self.external)))

    @staticmethod
    def install(root, *names):
        """Only file identities are needed. These fixtures never execute model code."""
        package = root / "ag_container"
        package.mkdir(parents=True, exist_ok=True)
        for name in names:
            (package / (name + ".py")).touch()

    def test_worker_path_never_implies_full_sdk(self):
        """An adaptive-only worker can run without advertising a resident planner."""
        self.install(self.external, "adaptive")
        self.assertEqual(container_sdk.worker_path(os.environ, "adaptive"), str(self.external))
        self.assertIsNone(container_sdk.worker_path(os.environ, "resident_batch"))
        self.assertIsNone(container_sdk.worker_path({"AG_CONTAINER_SDK": "."}, "adaptive"))
        self.assertIsNone(container_sdk.sdk_root())

    def test_bundled_sdk_wins_even_when_missing_an_optional_component(self):
        """Do not fill a missing capability from the external installation."""
        self.install(self.external, "__init__", "resident", "launch")
        self.assertEqual(container_sdk.sdk_root(), self.external)
        self.install(self.bundled, "__init__", "resident")
        container_sdk.sdk_root.cache_clear()
        self.assertEqual(container_sdk.sdk_root(), self.bundled)
        with patch.object(container_sdk, "import_module", side_effect=AssertionError):
            with self.assertRaises(ImportError):
                container_sdk.component(container_sdk.sdk_root(), "launch")

    def test_explicit_sdk_isolated_from_python_path(self):
        """A configured SDK works in an isolated host without changing other imports."""
        self.install(self.external, "__init__", "resident", "observed")
        package = self.external / "ag_container"
        (package / "__init__.py").write_text("raise AssertionError('full launcher loaded')")
        (package / "observed.py").write_text("from .resident import MARK")
        (package / "resident.py").write_text("MARK = 31")
        search_path = sys.path.copy()
        with patch.dict(sys.modules):
            sys.modules.pop("ag_container.observed", None)
            loaded = container_sdk.component(container_sdk.sdk_root(), "observed")
            self.assertEqual(loaded.MARK, 31)
            self.assertEqual(sys.path, search_path)
            self.assertIs(loaded, container_sdk.component(self.external, "observed"))
            with patch.dict(os.environ, AG_MEDIA_USE_CONTAINER="0"):
                with self.assertRaises(ImportError):
                    container_sdk.component(self.external, "observed")

    def test_preloaded_module_must_match_selected_root(self):
        """Reject modules already loaded from an unrelated location or lacking an origin."""
        self.install(self.external, "__init__", "resident", "observed")
        module = ModuleType("ag_container.observed")
        with patch.dict(sys.modules, {module.__name__: module}):
            for origin in (None, self.bundled / "ag_container/observed.py"):
                module.__file__ = origin
                with self.assertRaises(ImportError):
                    container_sdk.component(self.external, "observed")
            module.__file__ = self.external / "ag_container/observed.py"
            self.assertIs(container_sdk.component(self.external, "observed"), module)
