"""Check the offline model inventory against the slots that accept a synthesis request."""

import json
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

    @staticmethod
    def checkpoint(path, name="layer"):
        """Write a valid single-scalar safetensors fixture without ML dependencies."""
        header = json.dumps({name: {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}})
        data = header.encode().ljust((len(header) + 7) // 8 * 8)
        path.write_bytes(len(data).to_bytes(8, "little") + data + bytes(4))

    def qwen_folder(self):
        """Exercise the real installation probe on a miniature offline model."""
        self.ready.side_effect = self.native_ready
        self.enterContext(patch.object(engines.commercial_voice, "PYTHON", self.root / "python"))
        folder = self.root / "commercial" / "qwen"
        (folder / "speech_tokenizer").mkdir(parents=True)
        for name in ("config.json", "tokenizer_config.json", "vocab.json", "speech_tokenizer/config.json"):
            (folder / name).write_text('{"fixture":true}')
        (folder / "merges.txt").write_text("a b")
        self.checkpoint(folder / "speech_tokenizer/model.safetensors")
        index = {"weight_map": {"layer": "part.safetensors"}, "metadata": {"total_size": 4}}
        (folder / "model.safetensors.index.json").write_text(json.dumps(index))
        return folder

    def test_qwen_partial_installation(self):
        """A broken or replaced checkpoint must change readiness in the same session."""
        folder = self.qwen_folder()
        self.assertEqual(self.inventory()["builtin.qwen"]["synthesis"]["state"], "download")
        shard = folder / "part.safetensors"
        shard.touch()
        self.assertFalse(self.inventory()["builtin.qwen"]["installed"])
        self.checkpoint(shard)
        self.assertTrue(self.inventory()["builtin.qwen"]["recommended"])
        for path in (shard, folder / "speech_tokenizer/model.safetensors", folder / "vocab.json"):
            complete = path.read_bytes()
            path.write_bytes(complete[:-1])
            row = self.inventory()["builtin.qwen"]
            self.assertFalse(row["installed"])
            self.assertFalse(row["recommended"])
            self.assertEqual(row["synthesis"]["action"], "download")
            path.write_bytes(complete)
            self.assertTrue(self.inventory()["builtin.qwen"]["recommended"])
        shard.unlink()
        row = self.inventory()["builtin.qwen"]
        self.assertTrue(row["artifactReady"])
        self.assertEqual(row["synthesis"]["state"], "download")
        self.assertFalse(row["recommended"])

    def test_qwen_damaged_index_keeps_catalog_usable(self):
        """Reject invalid mappings, missing tensors, incorrect totals and non-local parts."""
        folder = self.qwen_folder()
        self.checkpoint(folder / "part.safetensors")
        self.checkpoint(folder.parent / "other.safetensors")
        for mapping in (None, [], {}, {"layer": []}, {"layer": "../other.safetensors"},
                        {"wrong": "part.safetensors"}):
            with self.subTest(mapping=mapping):
                (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
                self.assertFalse(self.native_ready("qwen"))
                self.assertIn("builtin.omnivoice", self.inventory())
        index = {"weight_map": {"layer": "part.safetensors"}, "metadata": {"total_size": 5}}
        (folder / "model.safetensors.index.json").write_text(json.dumps(index))
        self.assertFalse(self.native_ready("qwen"))

    def test_chatterbox_requires_complete_tokenizer_weights(self):
        """Reject truncated data even behind the installer's pinned snapshot symlink."""
        voice = engines.commercial_voice
        self.enterContext(patch.object(voice, "PYTHON", self.root / "python"))
        folder = self.root / "commercial/chatterbox"
        folder.mkdir(parents=True)
        (folder / "config.json").write_text('{"fixture":true}')
        (folder / "tokenizer.json").write_text('{"fixture":true}')
        self.checkpoint(folder / "model.safetensors")
        repo, revision = voice.REVISIONS["s3tokenizer"]
        cache = folder.parent / "hub" / ("models--" + repo.replace("/", "--"))
        snapshot = cache / "snapshots" / revision
        snapshot.mkdir(parents=True)
        (cache / "refs").mkdir()
        (cache / "refs/main").write_text(revision)
        (snapshot / "config.json").write_text('{"fixture":true}')
        weights = folder.parent / "model.safetensors"
        self.checkpoint(weights)
        (snapshot / "model.safetensors").symlink_to(weights)
        self.assertTrue(self.native_ready("chatterbox"))
        weights.write_bytes(weights.read_bytes()[:-1])
        self.assertFalse(self.native_ready("chatterbox"))
