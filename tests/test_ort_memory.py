"""Check lazy per-worker ORT policy without requiring optional OCR wheels."""

from contextlib import nullcontext
import os
import sys
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from voice_studio.vision.ort_memory import build_ocr


class FakeOCR:
    """Consume injected sessions only at the point RapidOCR builds each stage."""

    def __init__(self, params):
        """Keep the worker parameters and begin with two unloaded stages."""
        self.params = params
        self.cfg = SimpleNamespace(
            Det=SimpleNamespace(model_path="det.onnx"),
            Rec=SimpleNamespace(model_path="eslav.onnx"),
            EngineConfig=SimpleNamespace(onnxruntime=object()),
        )
        self.text_det = self.text_rec = None

    def _load_det_model(self):
        """
        Return the injected detector or the normal loader marker in rec mode.
        """
        if self.text_det is None:
            self.text_det = getattr(self.cfg.Det, "session", "normal")
        return self.text_det

    def _load_rec_model(self):
        """
        Return the recognizer session retained after the first injection.
        """
        if self.text_rec is None:
            self.text_rec = self.cfg.Rec.session
        return self.text_rec


class OrtMemoryTests(TestCase):
    """Verify policy selection, option isolation, stage caching and failure cleanup."""

    def setUp(self):
        """Replace only optional dependencies for the duration of each test."""
        self.options = Mock(enable_mem_pattern=True, enable_mem_reuse=True, enable_cpu_mem_arena=False)
        self.init_options = Mock(return_value=self.options)
        self.session = Mock()
        modules = {
            "omegaconf": SimpleNamespace(flag_override=Mock(return_value=nullcontext())),
            "onnxruntime": SimpleNamespace(InferenceSession=self.session),
            "rapidocr.inference_engine.onnxruntime": SimpleNamespace(
                OrtInferSession=SimpleNamespace(_init_sess_opts=self.init_options)
            ),
        }
        self.enterContext(patch.dict(sys.modules, modules))
        self.enterContext(patch.dict(os.environ, AG_CONTAINER_ORT_MEMORY="both"))

    def test_default_and_off_keep_original_class(self):
        """No special session or class should be made for a normal run."""
        params = {"Rec.rec_batch_num": 2}
        del os.environ["AG_CONTAINER_ORT_MEMORY"]
        for mode in (None, "", "off"):
            if mode is not None:
                os.environ["AG_CONTAINER_ORT_MEMORY"] = mode
            model = build_ocr(FakeOCR, params)
            self.assertIs(type(model), FakeOCR)
            self.assertIs(model.params, params)
        self.session.assert_not_called()

    def test_invalid_mode_fails_before_construction(self):
        """Reject a misspelled experiment instead of measuring the baseline."""
        os.environ["AG_CONTAINER_ORT_MEMORY"] = "unknown"
        with self.assertRaisesRegex(ValueError, "AG_CONTAINER_ORT_MEMORY"):
            build_ocr(FakeOCR, {})
        self.session.assert_not_called()

    def test_rec_is_lazy_and_policy_is_bound_to_worker(self):
        """A later environment change must not reconfigure an existing worker."""
        os.environ["AG_CONTAINER_ORT_MEMORY"] = "rec"
        model = build_ocr(FakeOCR, {})
        os.environ["AG_CONTAINER_ORT_MEMORY"] = "nopack"
        self.assertEqual(model._load_det_model(), "normal")
        self.session.assert_not_called()
        self.assertIs(model._load_rec_model(), model._load_rec_model())
        self.session.assert_called_once_with(
            "eslav.onnx", sess_options=self.options, providers=["CPUExecutionProvider"]
        )
        self.init_options.assert_called_once_with(model.cfg.EngineConfig.onnxruntime)
        self.assertFalse(self.options.enable_mem_pattern)
        self.assertFalse(self.options.enable_cpu_mem_arena)
        self.assertTrue(self.options.enable_mem_reuse)
        self.options.add_session_config_entry.assert_not_called()
        self.assertFalse(hasattr(model.cfg.Rec, "session"))

    def test_both_configures_once_per_stage(self):
        """Repeated lazy calls must not create additional native sessions."""
        model = build_ocr(FakeOCR, {})
        self.session.side_effect = [object(), object()]
        detector = model._load_det_model()
        self.assertIs(model._load_det_model(), detector)
        self.assertFalse(self.options.enable_mem_pattern)
        self.assertFalse(hasattr(model.cfg.Det, "session"))
        self.assertIsNot(detector, model._load_rec_model())
        self.assertEqual([call.args[0] for call in self.session.call_args_list], ["det.onnx", "eslav.onnx"])
        self.options.add_session_config_entry.assert_not_called()

    def test_nopack_explicitly_disables_prepacking(self):
        """Only this experimental policy opts out of weight prepacking."""
        os.environ["AG_CONTAINER_ORT_MEMORY"] = "nopack"
        build_ocr(FakeOCR, {})._load_rec_model()
        self.options.add_session_config_entry.assert_called_once_with("session.disable_prepacking", "1")
        self.assertFalse(self.options.enable_mem_pattern)

    def test_partial_construction_drops_temporary_session(self):
        """A failed decoder initialization must not pin a failed session in config."""
        model = build_ocr(FakeOCR, {})
        with patch.object(FakeOCR, "_load_rec_model", side_effect=RuntimeError("decoder")):
            with self.assertRaisesRegex(RuntimeError, "decoder"):
                model._load_rec_model()
        self.assertFalse(hasattr(model.cfg.Rec, "session"))
        self.assertIsNone(model.text_rec)
        model._load_rec_model()
        self.assertEqual(self.session.call_count, 2)
