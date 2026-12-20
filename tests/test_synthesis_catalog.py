"""Check the offline model inventory against the slots that accept a synthesis request."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from voice_studio.builtin_mods import catalog, manager
from voice_studio.mod_api import model_inventory
from voice_studio.mods import ModRegistry
from voice_studio.synthesis import engines


class SynthesisCatalogTests(unittest.TestCase):
    """Use the production model view with isolated weights and no server requests."""

    def setUp(self):
        """
        Give F5 an installed checkpoint and make only Qwen ready in normal mode.
        """
        root = Path(self.enterContext(TemporaryDirectory()))
        self.root = root
        self.enterContext(patch("voice_paths.MODELS_DIR", root))
        self.enterContext(patch.dict(os.environ, {
            "VOICE_MODELS_DIR": str(root), "VOICE_RESEARCH_ENGINES": "0",
            "VOICE_F5_CHECKPOINT": str(root / "f5"), "VOICE_F5_VOCAB": str(root / "vocab"),
            "VOICE_F5_PYTHON": str(root / "python"),
        }))
        for name in ("f5", "vocab", "python"):
            (root / name).touch()
        self.registry = ModRegistry(root / "mods", builtin_manifests=catalog.manifests())
        self.enterContext(patch.object(manager.jobs, "supported", return_value=True))
        self.enterContext(patch.object(engines, "fish_request", side_effect=AssertionError("network")))
        self.native_ready = engines.commercial_voice.ready
        self.ready = self.enterContext(patch.object(engines.commercial_voice, "ready",
                                                   side_effect=lambda model: model == "qwen"))

    def inventory(self):
        """
        Return Russian TTS rows by ID and fail if any provider appears twice.
        """
        result = model_inventory(self.registry, {"task": "tts", "language": "ru-RU",
                                                 "capability": "synthesis.tts", "memoryMiB": 8192})
        rows = {row["id"]: row for row in result["providers"]}
        self.assertEqual(len(rows), len(result["providers"]))
        return rows

    def test_normal_mode_matches_slots(self):
        """
        A present research checkpoint cannot win against available production engines.
        """
        rows = self.inventory()
        with patch.object(engines, "current_snapshot", return_value=self.registry.snapshot()):
            available = engines.availability(False, "ru")
        self.assertEqual([key for key, row in rows.items() if row["recommended"]], ["builtin.qwen"])
        for slot, engine in available.items():
            route = rows["builtin." + slot]["synthesis"]
            self.assertEqual(route["slots"], [slot])
            self.assertEqual(route["state"] == "ready", engine["ready"])
        self.assertTrue(rows["builtin.f5"]["installed"])
        self.assertEqual(rows["builtin.f5"]["synthesis"]["state"], "requires_mode")
        self.assertIn("исследовательском", rows["builtin.f5"]["reason"])

    def test_research_and_server_probe(self):
        """
        Switch modes between requests and leave the service connection unchecked.
        """
        os.environ["VOICE_RESEARCH_ENGINES"] = "1"
        rows = self.inventory()
        self.assertEqual(rows["builtin.f5"]["synthesis"]["slots"], ["f5"])
        self.assertTrue(rows["builtin.f5"]["recommended"])
        self.assertEqual(rows["builtin.fish"]["synthesis"]["state"], "connect")
        self.assertFalse(rows["builtin.fish"]["recommended"])
        Path(os.environ["VOICE_F5_VOCAB"]).unlink()
        row = self.inventory()["builtin.f5"]
        self.assertFalse(row["recommended"])
        self.assertEqual(row["synthesis"]["state"], "connect")

    def test_explicit_research_override(self):
        """
        A selected F5 can service normal slots even without a dedicated F5 row in synthesis.
        """
        self.registry.select("synthesis.tts", "builtin.f5")
        rows = self.inventory()
        self.assertTrue(rows["builtin.f5"]["recommended"])
        self.assertEqual(rows["builtin.f5"]["synthesis"], {
            "source": "override", "state": "ready", "action": "try",
            "slots": list(engines.commercial_voice.MODELS),
        })
        self.assertEqual(rows["builtin.qwen"]["synthesis"]["state"], "overridden")
        self.assertFalse(rows["builtin.qwen"]["recommended"])
        Path(os.environ["VOICE_F5_PYTHON"]).unlink()
        self.assertFalse(any(row["recommended"] for row in self.inventory().values()))

    def test_install_and_missing_weights_after_refresh(self):
        """
        Preserve the selected variant when the engine becomes unavailable.
        """
        self.registry.select("synthesis.tts", "builtin.omnivoice", model_id="quality")
        row = self.inventory()["builtin.omnivoice"]
        self.assertEqual(row["synthesis"]["action"], "download")
        self.assertEqual(row["modelId"], "quality")
        self.assertFalse(row["recommended"])
        self.ready.side_effect = lambda model: model == "omnivoice"
        self.assertTrue(self.inventory()["builtin.omnivoice"]["recommended"])
        self.ready.side_effect = lambda model: False
        rows = self.inventory()
        self.assertEqual(rows["builtin.omnivoice"]["synthesis"]["state"], "download")
        self.assertFalse(any(row["recommended"] for row in rows.values()))

    def test_qwen_partial_installation(self):
        """
        Recheck the actual shard list after installing or removing a file in the same session.
        """
        self.ready.side_effect = self.native_ready
        self.enterContext(patch.object(engines.commercial_voice, "PYTHON", self.root / "python"))
        folder = self.root / "commercial" / "qwen"
        (folder / "speech_tokenizer").mkdir(parents=True)
        (folder / "config.json").touch()
        (folder / "speech_tokenizer/model.safetensors").touch()
        (folder / "model.safetensors.index.json").write_text('{"weight_map":{"layer":"part.safetensors"}}')
        self.assertEqual(self.inventory()["builtin.qwen"]["synthesis"]["state"], "download")
        shard = folder / "part.safetensors"
        shard.touch()
        self.assertTrue(self.inventory()["builtin.qwen"]["recommended"])
        shard.unlink()
        row = self.inventory()["builtin.qwen"]
        self.assertTrue(row["artifactReady"])
        self.assertEqual(row["synthesis"]["state"], "download")
        self.assertFalse(row["recommended"])
