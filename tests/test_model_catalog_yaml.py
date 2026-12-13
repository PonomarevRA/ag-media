"""Check the packaged inventory and recommendations with isolated model and mod paths."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from voice_studio.builtin_mods import catalog, manager
from voice_studio.mods import ModError, ModRegistry
from voice_studio.mod_api import model_inventory
from voice_studio.mods.model_options import model_catalog
from voice_studio.mods.model_install import install_model
from voice_studio.speech.transcription_languages import WHISPER_LANGUAGES
from voice_studio.vision.depth_anything import MODEL_BYTES, MODEL_PARTS


class CatalogTests(unittest.TestCase):
    """Use real manifest validation with deterministic installer and filesystem responses."""

    def setUp(self):
        """Keep test files and registry state outside the user's model store."""
        root = Path(self.enterContext(TemporaryDirectory()))
        self.root = root
        self.enterContext(patch("voice_paths.MODELS_DIR", root))
        self.enterContext(patch.dict("os.environ", {"VOICE_MODELS_DIR": str(root), "VOICE_WHISPER_MODEL": ""}))
        self.ready = self.enterContext(patch.object(manager.jobs, "group_ready", return_value=False))
        self.supported = self.enterContext(patch.object(manager.jobs, "supported", return_value=True))
        self.registry = ModRegistry(root / "mods", builtin_manifests=catalog.manifests())

    def providers(self, **options):
        """Return enriched rows while preserving the original compact view."""
        full = self.registry.catalog()
        compact = model_catalog(full)
        before = deepcopy(compact)
        result = manager.enrich_catalog(compact, full, **options)
        self.assertEqual(before, compact)
        self.assertNotIn(str(self.root), json.dumps(result))
        return {row["id"]: row for row in result["providers"]}

    def test_model_projection_matches_full_catalog(self):
        """Check scoped inventory, variants, imports and isolation against the full path."""
        self.registry.create_template("sample", "whisper-local")
        source = self.root / "example.bin"
        source.write_bytes(b"lmggfixture")
        install_model(self.registry, id="speech", capability="speech.asr", path=source)
        full = self.registry.catalog()
        for capability in (None, "speech.asr", "vision.objects", "unknown"):
            expected = manager.enrich_catalog(model_catalog(full, capability), full,
                                              data_dir=self.registry.data_dir)
            actual = model_inventory(self.registry, {"capability": capability})
            self.assertEqual(expected, actual)
            self.assertNotIn(str(self.root), json.dumps(actual))
        view = self.registry.model_view("vision.objects")
        view["mods"][0]["manifest"]["availability"].clear()
        self.assertEqual(full, self.registry.catalog())

    def test_inventory(self):
        """Pin the runtime identity and existing language contracts of the YAML inventory."""
        self.assertEqual(len(catalog.MODELS), len(catalog.CATALOG))
        self.assertTrue(all(len(item) == 6 for item in catalog.MODELS))
        self.assertEqual(catalog.CATALOG["whisper-base"]["languages"], WHISPER_LANGUAGES)
        self.assertEqual(catalog.CATALOG["depth-anything"]["path"], "/".join(MODEL_PARTS))
        self.assertEqual(catalog.CATALOG["depth-anything"]["capability"], "vision.depth")
        providers = self.providers()
        self.assertEqual({row["group"] for row in providers.values()}, catalog.MODEL_GROUPS)
        self.assertEqual(providers["builtin.gigaam-v4"]["languages"], ["ru"])
        self.assertEqual(providers["builtin.qwen"]["engineFamily"], "mlx-audio")
        self.assertIsNone(providers["builtin.fish"]["installed"])
        self.assertFalse(providers["builtin.fish"]["recommended"])

    def test_duplicate_or_traversal_rejected(self):
        """Reject conflicting model IDs and paths outside the model directory."""
        path = self.root / "bad.yaml"
        source = json.loads(Path(catalog.__file__).with_suffix(".yaml").read_text())
        model = source["models"][0]
        for rows, error in (([model, model], ValueError), ([{**model, "path": "../bad"}], ModError)):
            path.write_text(json.dumps({"version": 1, "models": rows}))
            with self.assertRaises(error):
                catalog.load_catalog(path)

    def test_task_memory_and_platform(self):
        """A missing depth model can be suggested for installation within its weight budget."""
        rows = self.providers(task="depth", memory_mib=19)
        self.assertEqual([key for key, row in rows.items() if row["recommended"]], ["builtin.depth-anything"])
        depth = rows["builtin.depth-anything"]
        self.assertIsNone(depth["sizeBytes"])
        self.assertFalse(depth["installed"])
        self.assertEqual(depth["memoryMiB"], 19)
        self.assertEqual(depth["installGroup"], "depth-anything")
        self.assertFalse(self.providers(task="depth", memory_mib=18)["builtin.depth-anything"]["recommended"])
        self.supported.return_value = False
        self.assertFalse(self.providers(task="depth")["builtin.depth-anything"]["recommended"])

    def test_local_size_and_installation(self):
        """Read a newly installed file without reloading the registry or hashing weights."""
        path = self.root.joinpath(*MODEL_PARTS)
        path.parent.mkdir(parents=True)
        with path.open("wb") as stream:
            stream.truncate(MODEL_BYTES)
        self.ready.return_value = True
        row = self.providers(task="vision.depth")["builtin.depth-anything"]
        self.assertEqual(row["sizeBytes"], MODEL_BYTES)
        self.assertTrue(row["installed"])
        self.assertTrue(row["recommended"])

    def test_language_and_disabling(self):
        """Do not suggest language-mismatched or disabled providers, even if installed."""
        self.ready.return_value = True
        row = self.providers(task="asr", language="ru-RU")["builtin.gigaam-v4"]
        self.assertTrue(row["recommended"])
        self.assertFalse(self.providers(task="asr", language="en")["builtin.gigaam-v4"]["recommended"])
        mods = self.registry.catalog()["mods"]
        gigaam = next(item for item in mods if item["id"] == "builtin.gigaam-v4")
        self.registry.enable(gigaam["id"], gigaam["fingerprint"], False)
        self.assertFalse(self.providers(task="asr", language="ru")["builtin.gigaam-v4"]["recommended"])

    def test_imported_weights(self):
        """Show the local size and detect changed or redirected imported weights."""
        for mod_id, capability, suffix, data in [("objects", "vision.objects", ".onnx", b"\x08fixture"),
                                                  ("speech", "speech.asr", ".bin", b"lmggfixture")]:
            source = self.root / ("test" + suffix)
            source.write_bytes(data)
            install_model(self.registry, id=mod_id, capability=capability, path=source)
            root = self.registry.data_dir
            item = self.providers(data_dir=root)[mod_id]
            self.assertTrue(item["installed"])
            self.assertIsNone(item["compatible"])
            self.assertFalse(item["recommended"])
            self.assertEqual(len(data), item["sizeBytes"])
            weights = root / "weights" / mod_id / ("model" + suffix)
            weights.write_bytes(data + b"changed")
            self.assertFalse(self.providers(data_dir=root)[mod_id]["installed"])
            weights.unlink()
            weights.symlink_to(source)
            redirected = self.providers(data_dir=root)[mod_id]
            self.assertFalse(redirected["installed"])
            self.assertIsNone(redirected["sizeBytes"])

    def test_user_paths_never_probed(self):
        """Keep injected manifest paths private, even with a builtin-looking provider ID."""
        provider = dict(id="builtin.qwen", origin="user", capability="synthesis.tts", enabled=True)
        manifest = {"availability": {"files": ["/private/sentinel"]}}
        full = {"mods": [{"id": provider["id"], "manifest": manifest}]}
        with patch.object(manager, "_local_bytes", side_effect=AssertionError):
            result = manager.enrich_catalog({"providers": [provider]}, full, memory_mib=4096)
        row, = result["providers"]
        self.assertIsNone(row["sizeBytes"])
        self.assertIsNone(row["compatible"])
        self.assertFalse(row["recommended"])
        self.assertNotIn("sentinel", json.dumps(result))
