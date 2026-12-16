"""Verify trial isolation, failure handling and the meaning of model comparison metrics."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave

from voice_studio.mod_api import mod_operation
from voice_studio.mod_runtime import execution_scope, layer_fingerprint
from voice_studio.mods import ModError, ModRegistry
from voice_studio.mods.benchmark import compare_models
from voice_studio.mods.model_install import install_model
from voice_studio.vision.depth_anything import model_stamp


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        """Enable a deterministic ASR adapter and a matching test synthesis adapter."""
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.registry = ModRegistry(self.root / "mods")
        self.wav = self.root / "test.wav"
        with wave.open(str(self.wav), "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", ""))
            stream.writeframes(bytes(32000))
        folder = self.registry.directory / "fixture"
        folder.mkdir(parents=True)
        settings = {"asr": "wrong", "tts": "exact", "objects": "exact"}
        capabilities = {"asr": "speech.asr", "tts": "synthesis.tts", "objects": "vision.objects"}
        properties = {key: {"type": "string", "enum": ["wrong", "exact", "broken"]} for key in settings}
        manifest = {"apiVersion": 1, "id": "fixture", "name": "Fixture", "version": "1.0.0",
                    "capabilities": [{"id": cap, "entrypoint": f"worker.py:{key}", "modelSetting": key}
                                     for key, cap in capabilities.items()],
                    "settings": settings, "settingsSchema": {"type": "object", "properties": properties},
                    "license": "MIT", "provenance": "test"}
        (folder / "mod.json").write_text(json.dumps(manifest))
        (folder / "worker.py").write_text("""
def asr(payload, settings):
    if settings['asr'] == 'broken':
        return []
    text = 'two words' if settings['asr'] == 'exact' else 'two'
    return [{'transcription': [{'text': text, 'offsets': {'from': 0, 'to': 500}}]}]

def tts(payload, settings):
    import shutil
    job = payload['job']
    shutil.copyfile(job['references'][0]['path'], job['output'])
    return {'status': 'ok'}

def objects(payload, settings):
    return {}
""")
        self.registry.enable("fixture", self.registry.catalog()["mods"][0]["fingerprint"])
        self.registry.select("speech.asr", "fixture", model_id="wrong")
        self.candidates = [{"id": "fixture", "modelId": choice} for choice in ("wrong", "exact")]

    def test_comparison_does_not_change_live_selection_or_revision(self):
        """Rank the actual transcripts and ignore one broken provider without falling back."""
        before = self.registry.catalog()
        self.candidates.append({"id": "fixture", "modelId": "broken"})
        result = compare_models(self.registry, "speech.asr", self.candidates, self.wav, "two words", repeats=2)
        self.assertEqual(result["winner"]["modelId"], "exact")
        self.assertEqual([row.get("loss") for row in result["results"]], [.5, 0, None])
        self.assertEqual(len(result["results"][0]["timesMs"]), 2)
        self.assertEqual(result["results"][2]["status"], "failed")
        self.assertEqual(self.registry.catalog(), before)

    def test_tts_judge_is_constant(self):
        """Changing TTS variants must not implicitly change the ASR judge."""
        with patch("voice_studio.mods.benchmark.speaker_cosine", side_effect=[.713, ValueError()]):
            result = compare_models(self.registry, "synthesis.tts", self.candidates, self.wav, "two words",
                                    reference_text="test")
        self.assertEqual([row["speakerCosine"] for row in result["results"]], [.713, None])
        self.assertEqual(result["judge"], "fixture")
        self.assertEqual([row["loss"] for row in result["results"]], [.5, .5])

    def test_object_counts_and_no_winner_on_failure(self):
        """Measure duplicate counts independently of order and never promote an unopposed model."""
        with patch("voice_studio.mods.benchmark._vision", side_effect=[["dog", "car"], ValueError()]):
            result = compare_models(self.registry, "vision.objects", self.candidates, self.wav, "car,dog,dog")
        self.assertEqual(result["results"][0]["loss"], .2)
        self.assertIsNone(result["winner"])

    def test_invalid_or_duplicate_candidate_rejected_before_execution(self):
        """Compare distinct effective model settings, including a candidate with implicit defaults."""
        with patch("voice_studio.mods.benchmark._infer") as worker:
            for name in ["wrong", "unknown"]:
                with self.assertRaises(ModError):
                    compare_models(self.registry, "speech.asr", [{"id": "fixture"}, {"id": "fixture", "modelId": name}],
                                   self.wav, "two words")
            worker.assert_not_called()

    def test_depth_resource_in_scene_cache(self):
        """A compatible imported ONNX selection must replace the depth asset and invalidate scene data."""
        path = self.root / "depth.onnx"
        path.write_bytes(b"\x08fixture")
        model = install_model(self.registry, id="mine", capability="vision.depth", path=path)
        self.registry.enable("mine", model["fingerprint"])
        with execution_scope(self.registry.snapshot()):
            before = layer_fingerprint("scene")
        self.registry.select("vision.depth", "mine")
        with execution_scope(self.registry.snapshot()), patch("voice_studio.vision.depth_anything.runtime_ready", return_value=True):
            self.assertNotEqual(before, layer_fingerprint("scene"))
            self.assertEqual(model_stamp()[:2], ["mine", path.stat().st_size])
        other = install_model(self.registry, id="second", capability="vision.depth", path=path)
        self.registry.enable("second", other["fingerprint"])
        target = self.root / "depth.png"
        target.write_bytes(b"fixture")
        with patch("voice_studio.mods.benchmark._vision", side_effect=[.8, .3]):
            result = compare_models(self.registry, "vision.depth", [{"id": "mine"}, {"id": "second"}],
                                    self.wav, str(target))
        self.assertEqual(result["winner"]["id"], "second")
        self.assertEqual(result["metric"], "relativeDepthMAE")

    def test_inventory_external_lookup_is_opt_in(self):
        """A nested list is discoverable without reconfiguring a remote engine."""
        external = [{"id": "mlx-audio", "curated_models": [{"key": "test"}]}]
        with patch("voice_studio.mod_api.registry", return_value=self.registry), \
                patch("voice_studio.synthesis.external_tts.discover", return_value={"models": external}) as probe:
            mod_operation("models")
            mod_operation("models", {"capability": "speech.asr", "includeExternal": True})
            probe.assert_not_called()
            self.assertEqual(mod_operation("models", {"includeExternal": True})["externalEngines"], external)
            probe.assert_called_once()
