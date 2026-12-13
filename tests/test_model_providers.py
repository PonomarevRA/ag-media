"""Verify the model picker against isolated real mod processes, never the user's settings."""

import json
from pathlib import Path
import shutil
from threading import Event
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from voice_studio.mod_api import mod_operation
from voice_studio.mod_runtime import current_snapshot, execution_scope
from voice_studio.mods import ModError, ModExecutionError, ModRegistry
from voice_studio.mods.model_options import model_catalog
from voice_studio.synthesis.engines import generate
from voice_studio.synthesis.generated_media import synthesize_media


WORKER = """
def run(payload, settings):
    import subprocess
    import wave
    from pathlib import Path
    output = Path(payload['job']['output'] if 'job' in payload else payload['output'])
    if payload.get('prompt') == 'invalid':
        output.write_bytes(b'broken')
    elif payload.get('prompt') == 'mov':
        output.write_bytes(b'0000ftypqt  ')
    elif payload.get('prompt') == 'truncated':
        output.write_bytes(b'0000ftypmp42')
    elif output.suffix == '.mp4':
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=blue:s=64x64:d=0.2',
                        '-vcodec', 'mpeg4', str(output)], check=True)
    else:
        with wave.open(str(output), 'wb') as audio:
            audio.setparams((1, 2, 16000, 0, 'NONE', ''))
            count = 3200 if settings['checkpoint'] == 'fast' else 6400
            audio.writeframes(bytes(2 * count))
    return {'status': 'ok'}
"""


class ModelProviderTests(unittest.TestCase):
    """Keep package creation, settings, worker outputs and cache checks in one temporary workspace."""

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.registry = ModRegistry(self.root / "mods")
        self.folder = self.registry.directory / "fixture"
        self.folder.mkdir(parents=True)
        (self.folder / "render.py").write_text(WORKER)
        self.manifest = {
            "apiVersion": 1, "id": "fixture", "name": "Fixture", "version": "1.0.0",
            "capabilities": [{"id": "synthesis.audio", "entrypoint": "render.py:run",
                              "modelSetting": "checkpoint"}],
            "settings": {"checkpoint": "fast", "gain": 1},
            "settingsSchema": {"type": "object", "properties": {
                "gain": {"type": "integer"},
                "checkpoint": {"type": "string", "enum": ["fast", "full"],
                               "enumLabels": ["Fast", "Full"]}}},
            "license": "MIT", "provenance": "test",
        }

    def install(self, capability):
        """Enable only the exact package bytes emitted for this test."""
        self.manifest["capabilities"][0]["id"] = capability
        (self.folder / "mod.json").write_text(json.dumps(self.manifest))
        item = self.registry.catalog()["mods"][0]
        self.registry.enable("fixture", item["fingerprint"])

    def test_select_through_api_captures_variant_and_preserves_siblings(self):
        self.install("synthesis.tts")
        self.registry.configure("fixture", {"gain": 2})
        self.registry.select("synthesis.tts", "fixture", model_id="fast")
        old = self.registry.snapshot().to_wire()
        with patch("voice_studio.mod_api.registry", return_value=self.registry):
            catalog = mod_operation("models", {"capability": "synthesis.tts"})
            self.assertEqual(catalog["providers"][0]["choices"][1], {"id": "full", "name": "Full"})
            updated = mod_operation("select", {"capability": "synthesis.tts", "id": "fixture",
                                               "modelId": "full", "expectedRevision": catalog["revision"]})
        self.assertEqual(updated["revision"], catalog["revision"] + 1)
        self.assertEqual(updated["mods"][0]["settings"], {"gain": 2, "checkpoint": "full"})
        previous = self.registry.snapshot_from_wire(old)
        current = self.registry.snapshot()
        self.assertNotEqual(previous.fingerprint(["synthesis.tts"]), current.fingerprint(["synthesis.tts"]))
        self.assertEqual(previous.fingerprint(["speech.asr"]), current.fingerprint(["speech.asr"]))
        for snapshot, model, size in [(previous, "fast", 6444), (current, "full", 12844)]:
            with execution_scope(snapshot):
                path = self.root / (model + ".wav")
                generate("qwen", {"output": str(path), "text": "test"}, False)
                self.assertEqual(path.stat().st_size, size)
        self.registry.select("synthesis.tts", None)
        self.assertFalse(self.registry.catalog()["selections"])

    def test_queued_takes_keep_submission_choice(self):
        """Switch the durable model while the single synthesis worker is busy."""
        from voice_studio.app.studio import Studio

        self.install("synthesis.tts")
        self.registry.select("synthesis.tts", "fixture", model_id="fast")
        captured = []
        with patch("voice_studio.app.studio.Tracking"), patch("voice_studio.mod_runtime.REGISTRY", self.registry):
            studio = Studio(self.root / "studio")
            release = Event()
            studio.worker.submit(release.wait, 10)

            def observe(*args, **kwargs):
                """Observe the worker context before any optional model would be loaded."""
                captured.append(current_snapshot().selected_model("synthesis.tts"))
                studio.log_model_choice("run", "qwen", "reference")

            studio.run_synthesis = observe
            try:
                jobs = [("qwen", None, 1, "baseline", [])]
                studio.enqueue_synthesis("en", "sample", [], 0, jobs, None)
                self.registry.select("synthesis.tts", "fixture", model_id="full")
                studio.enqueue_synthesis("en", "sample", [], 0, jobs, None)
            finally:
                release.set()
                studio.worker.shutdown()
            self.assertEqual(captured, ["fast", "full"])
            params = studio.tracking.client.log_param.call_args_list
            self.assertEqual([call.args[2] for call in params if call.args[1] == "tts_checkpoint"], captured)
            self.assertNotIn("model_revision", [call.args[1] for call in params])

    def test_video_ocr_variant_reaches_scene_and_rejects_misaligned_results(self):
        """Check custom model output at the real video OCR boundary including its integer keys."""
        from voice_studio.vision.video_scene import recognize_primary_ocr

        (self.folder / "render.py").write_text("""
def run(payload, settings):
    job = payload['jobs'][0]
    key = '20' if job[1] == 'unexpected' else str(job[0])
    width = 1 if job[1] == 'invalid' else 0.1
    return [{key: [{'text': settings['checkpoint'], 'box': [0.2, 0.3, width, 0.1]}]}, {'local': 'ok'}]
""")
        self.install("vision.ocr")
        for variant in ["fast", "full"]:
            self.registry.select("vision.ocr", "fixture", model_id=variant)
            with execution_scope(self.registry.snapshot()):
                for source in ["invalid", "unexpected"]:
                    with self.assertRaises(ModExecutionError):
                        recognize_primary_ocr([(10, source, [0, 0, 1, 1], 100, 100)])
                readings, statuses, count, _ = recognize_primary_ocr([(10, "frame", [0, 0, 1, 1], 100, 100)])
                self.assertEqual((readings[10][0]["text"], statuses, count), (variant, {"local": "ok"}, 1))

    def test_bad_variant_stale_revision_or_incompatible_provider_roll_back(self):
        self.install("speech.asr")
        before = self.registry.catalog()
        for kwargs in ({"model_id": "missing"}, {"model_id": True}, {"expected_revision": 0}):
            with self.assertRaises(ModError):
                self.registry.select("speech.asr", "fixture", **kwargs)
        with self.assertRaises(ModError):
            self.registry.select("vision.scene-batch", "fixture", model_id="fast")
        with self.assertRaises(ModError):
            self.registry.select("speech.asr", None, model_id="fast")
        self.assertEqual(before, self.registry.catalog())

    def test_invalid_binding_and_duplicate_choices_are_never_executable(self):
        for key in ["undefined", "gain", "checkpoint"]:
            self.manifest["capabilities"][0]["modelSetting"] = key
            self.manifest["settingsSchema"]["properties"]["checkpoint"]["enum"] = ["fast", "fast"]
            (self.folder / "mod.json").write_text(json.dumps(self.manifest))
            self.assertEqual(self.registry.catalog()["mods"][0]["status"], "error")

    def test_whisper_template_inert_and_multi_model(self):
        catalog = self.registry.create_template("sample", "whisper-local")
        provider, = model_catalog(catalog, "speech.asr")["providers"]
        self.assertFalse(provider["enabled"])
        self.assertEqual(len(provider["choices"]), 3)
        self.assertEqual(provider["modelId"], "ggml-base.bin")

    def test_no_default_video_and_failed_render_does_not_publish(self):
        with execution_scope(self.registry.snapshot()), self.assertRaises(ModError):
            synthesize_media(self.root, "video", "sky", 200)
        self.install("synthesis.audio")
        self.registry.select("synthesis.audio", "fixture")
        with execution_scope(self.registry.snapshot()), self.assertRaises(ModError):
            synthesize_media(self.root, "audio", "invalid", 200)
        self.assertEqual(list((self.root / "generated").iterdir()), [])

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg needed")
    def test_video_container_and_duration_fail_closed(self):
        """A MOV signature, corrupt container or excessive duration must leave no published file."""
        self.install("synthesis.video")
        self.registry.select("synthesis.video", "fixture")
        with execution_scope(self.registry.snapshot()):
            for prompt in ("mov", "truncated"):
                with self.assertRaises(ModExecutionError):
                    synthesize_media(self.root, "video", prompt, 200)
            with patch("voice_studio.graph.media_graph_ingest.probe_source",
                       return_value={"kind": "video", "durationMs": 120001}):
                with self.assertRaisesRegex(ModExecutionError, "exceeds"):
                    synthesize_media(self.root, "video", "long", 200)
        self.assertEqual(list((self.root / "generated").iterdir()), [])

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg needed")
    def test_verified_generated_files_with_real_streams(self):
        for kind in ("audio", "video"):
            capability = "synthesis." + kind
            self.install(capability)
            self.registry.select(capability, "fixture", model_id="fast")
            with execution_scope(self.registry.snapshot()):
                result = synthesize_media(self.root, kind, "fixture", 200)
            self.assertEqual(result["kind"], kind)
            self.assertEqual(result["modelId"], "fast")
            self.assertEqual(result["durationMs"], 200)
            self.assertTrue(Path(result["path"]).is_file())
