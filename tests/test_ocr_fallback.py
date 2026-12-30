"""Exercise the fallback selector using real Studio snapshots and isolated model files."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from voice_studio import mod_runtime as runtime
from voice_studio.graph.frame_change_graph import complete_crop_ocr
from voice_studio.graph.media_stage_cache import usable_scene
from voice_studio.mods.model_options import model_catalog
from voice_studio.vision import pp_ocr, scene_ocr
from voice_studio.vision.image_status import ocr_coverage
from voice_studio.vision.ocr_fallback import CAPABILITY, PADDLE, TESSERACT, ocr_fingerprint


class FallbackTests(TestCase):
    """Drive ordinary scene OCR with a deterministic native result for every crop."""

    def setUp(self):
        """Keep all local choices independent of the developer's installed models."""
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, VOICE_MEDIA_MODS_DIR=str(root / "mods"), VOICE_SCENE_OCR="auto"))
        os.environ.pop("VOICE_MOD_SNAPSHOT", None)
        self.enterContext(patch.object(runtime, "REGISTRY", None))
        self.registry = runtime.registry()
        for language in ("rus", "eng"):
            (root / (language + ".traineddata")).touch()
        self.enterContext(patch.object(scene_ocr, "TESSDATA", root))
        self.enterContext(patch.object(scene_ocr.shutil, "which", return_value="tesseract"))
        self.ready = self.enterContext(patch.object(pp_ocr, "ready", return_value=True))
        self.pp = self.enterContext(patch.object(pp_ocr, "read_batch", return_value=[[]]))
        self.tess = self.enterContext(patch.object(scene_ocr, "read_tesseract", return_value=[]))
        self.native = self.enterContext(patch.object(scene_ocr, "native_readings", return_value=None))
        self.jobs = [(1, root / f"{i}.png", scene_ocr.FULL, 100, 100) for i in range(3)]

    def read(self, count=1, mode=11):
        """Use the same frozen selection as a production worker."""
        with runtime.execution_scope():
            return scene_ocr.read_batches(self.jobs[:count], page_mode=mode, compile_vision=False, backend=None)

    def test_repair_only_failures_and_preserve_blanks(self):
        """Two crops at the same timestamp can have different outcomes."""
        lines = [{"text": "Слово", "box": [.2, .3, .4, .5], "score": .97}]
        self.native.return_value = [lines, None, []]
        rows, stages = self.read(3)
        self.assertEqual(rows, [lines, [], []])
        self.assertEqual(stages, {"apple-vision": "partial", "pp-ocrv5": "ok"})
        self.assertEqual(self.pp.call_args.args[0], [self.jobs[1]])
        self.tess.assert_not_called()
        self.assertEqual(ocr_coverage(stages), "ok")
        self.assertTrue(complete_crop_ocr(stages))
        self.assertTrue(usable_scene({"status": "ok", "stages": stages}))

    def test_no_duplicate_fallback_on_success_or_blank(self):
        """A normal blank is valid, while a blank isolated label qualifies for repair."""
        self.native.return_value = [[]]
        self.assertEqual(self.read()[1], {"apple-vision": "ok"})
        self.pp.assert_not_called()
        for mode in (7, 13):
            self.assertEqual(self.read(mode=mode)[1]["pp-ocrv5"], "ok")

    def test_unavailable_auto_vs_explicit_and_partial(self):
        """Only automatic selection may use the legacy engine before installation."""
        self.ready.return_value = False
        self.assertEqual(self.read()[1], {"tesseract": "ok"})
        self.registry.select(CAPABILITY, PADDLE)
        self.assertEqual(self.read()[1], {"pp-ocrv5": "unavailable"})
        self.ready.return_value = True
        self.pp.return_value = [[], None]
        rows, stages = self.read(2)
        self.assertEqual(rows, [[], None])
        self.assertEqual(ocr_coverage(stages), "partial")
        self.assertFalse(usable_scene({"status": "ok", "stages": stages}))
        self.assertEqual(self.tess.call_count, 1)

    def test_persistence_worker_snapshot_and_cache_keys(self):
        """Change the durable setting while the previous run and worker are active."""
        auto = ocr_fingerprint()
        scene = runtime.layer_fingerprint("scene")
        speech = runtime.layer_fingerprint("speech")
        self.ready.return_value = False
        self.assertNotEqual(auto, ocr_fingerprint())
        self.assertNotEqual(scene, runtime.layer_fingerprint("scene"))
        self.ready.return_value = True
        with runtime.execution_scope():
            self.registry.select(CAPABILITY, TESSERACT)
            self.assertEqual(self.read()[1], {"pp-ocrv5": "ok"})
        runtime.REGISTRY = None
        self.assertEqual(self.read()[1], {"tesseract": "ok"})
        self.assertNotEqual(auto, ocr_fingerprint())
        self.assertNotEqual(scene, runtime.layer_fingerprint("scene"))
        self.assertEqual(speech, runtime.layer_fingerprint("speech"))
        env = runtime.worker_environment({})
        runtime.registry().select(CAPABILITY, None)
        with patch.dict(os.environ, env):
            self.assertEqual(self.read()[1], {"tesseract": "ok"})
        self.assertEqual(auto, ocr_fingerprint())

    def test_strict_primary_and_legacy_override(self):
        """Explicit primary providers and the legacy environment override take priority."""
        self.registry.select("vision.ocr", "builtin.apple-ocr")
        with self.assertRaisesRegex(RuntimeError, "Apple OCR"):
            scene_ocr.recognize(self.jobs[:1])
        self.registry.select("vision.ocr", TESSERACT)
        self.assertEqual(scene_ocr.recognize(self.jobs[:1])[1], {"tesseract": "ok"})
        self.registry.select("vision.ocr", None)
        with patch.dict(os.environ, VOICE_SCENE_OCR="tesseract"):
            self.assertEqual(self.read()[1], {"tesseract": "ok"})
        self.pp.assert_not_called()

    def test_disabled_default_and_separate_provider_catalog(self):
        """Disabling PP-OCR leaves Tesseract available independently for both roles."""
        catalog = self.registry.catalog()
        providers = model_catalog(catalog, CAPABILITY)["providers"]
        self.assertEqual({item["id"] for item in providers}, {PADDLE, TESSERACT})
        self.assertEqual(runtime.current_snapshot().selected(CAPABILITY), PADDLE)
        self.registry.enable(PADDLE, None, enabled=False)
        self.assertEqual(self.read()[1], {"tesseract": "ok"})
