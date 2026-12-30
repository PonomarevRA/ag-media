"""AC-13 engine checks with the optional, isolated PP-OCRv5 runtime."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import SkipTest, TestCase, skipUnless
from unittest.mock import Mock, patch

from voice_studio.provision.assets import PP_OCRV5
from voice_studio.vision import pp_ocr_worker

try:
    import rapidocr
except ModuleNotFoundError as error:
    if error.name != "rapidocr":
        raise
    raise SkipTest("Run in the isolated PP-OCRv5 runtime") from error

import cv2
import numpy as np
from rapidocr.ch_ppocr_rec import TextRecognizer, TextRecInput
from voice_studio.vision.pp_ocr_profiles import PilotOCR, _pool, _recognize


class PilotTests(TestCase):
    """Exercise per-image controls and optional offline model parity."""

    def setUp(self):
        """Remove inherited experiment switches to avoid contaminating controls."""
        keys = ("AC13_TRACE", "AC13_BUFFERS", "AC13_DET_MAX", "AC13_REC_BATCH")
        self.enterContext(patch.dict(os.environ, dict.fromkeys(keys, "")))

    def test_frame_roi_and_error_restore(self):
        """A failed landscape inference must not alter the next ROI or portrait."""
        observed = []
        session = Mock()
        detector = SimpleNamespace(limit_type="min", limit_side_len=736, session=session)

        def inspect(image, record):
            """Observe the live detector parameters at the upstream call boundary."""
            observed.append((detector.limit_type, detector.limit_side_len))
            detector.session(np.empty((1, 3, 32, 64)))
            if len(observed) == 1:
                raise RuntimeError("first frame")

        with TemporaryDirectory() as folder:
            trace = Path(folder) / "measurements.jsonl"
            os.environ.update(AC13_TRACE=str(trace), AC13_DET_MAX="1600", AC13_REC_BATCH="2")
            engine = PilotOCR({})
            engine.text_det = detector

            def detect(image):
                """Skip other pipeline stages for this detector isolation test."""
                return engine.detect_and_crop(image, {})

            with patch.object(rapidocr.RapidOCR, "detect_and_crop", side_effect=inspect), \
                    patch.object(rapidocr.RapidOCR, "__call__", side_effect=detect):
                with self.assertRaisesRegex(RuntimeError, "first frame"):
                    engine(np.empty((1080, 1920, 3), np.uint8))
                self.assertIs(detector.session, session)
                engine(np.empty((719, 1920, 3), np.uint8))
                engine(np.empty((1920, 720, 3), np.uint8))
            rows = [json.loads(row) for row in trace.read_text().splitlines()]
        self.assertEqual(observed, [("max", 1600), ("min", 736), ("max", 1600)])
        self.assertEqual(len(rows), 3)
        for row in rows:
            self.assertNotIn("det_pattern", row)
            self.assertEqual(row["det_shape"], [1, 3, 32, 64])
            self.assertEqual(row["rec_batch"], 2)
            self.assertEqual(row["rec_ms"], 0.0)
            self.assertGreaterEqual(row["ocr_ms"], row["det_ms"])
            self.assertFalse(row["pool"])

    def test_reject_untrusted_sdk_and_bad_settings(self):
        """Fail explicitly before opening an unsupported experiment or loading code."""
        for key, value in (("AC13_TRACE", "relative"), ("AC13_REC_BATCH", "0"),
                           ("AC13_DET_MAX", "1000"), ("AC13_BUFFERS", "yes")):
            with self.subTest(setting=key), patch.dict(os.environ, {key: value}):
                with self.assertRaises(ValueError):
                    PilotOCR({})
        with patch.dict(os.environ, AG_CONTAINER_SDK="/private/tmp"):
            self.assertEqual(type(_pool()).__module__, "workers.ag_container.buffer_pool")

    def test_rec_inputs_match_upstream_even_with_pool_bypass(self):
        """Compare actual RapidOCR tensors, including mixed aspect ratios and partial batches."""
        rng = np.random.default_rng(8)
        images = [rng.integers(0, 256, (40, width, 3), dtype=np.uint8)
                  for width in (700, 120, 190, 300, 100, 179, 90)]
        tensors = []

        def capture(batch):
            """Retain a test-only copy while the buffer still belongs to the caller."""
            self.assertEqual(batch.dtype, np.float32)
            self.assertTrue(batch.flags.c_contiguous)
            tensors.append(batch.copy())
            return [(str(float(item.sum())), 0.9) for item in batch]

        rec = TextRecognizer.__new__(TextRecognizer)
        rec.cfg = SimpleNamespace(lang_type=rapidocr.LangRec.ESLAV, font_path=None)
        rec.rec_image_shape = (3, 48, 320)
        rec.session = SimpleNamespace(infer_argmax=capture)
        rec.postprocess_op = lambda lines, *_args, **_options: (lines, [])
        pool_class = type(_pool())
        for size in (6, 4, 2):
            rec.rec_batch_num = size
            tensors.clear()
            expected = rec(TextRecInput(img=images))
            reference = list(tensors)
            for budget in (0, 8 * 1024 * 1024):
                pool = pool_class(max_bytes=budget)
                for _ in range(2):
                    tensors.clear()
                    actual = _recognize(rec, pool, images)
                    self.assertEqual(actual.txts, expected.txts)
                    self.assertEqual(actual.scores, expected.scores)
                    for candidate, baseline in zip(tensors, reference, strict=True):
                        self.assertEqual(candidate.shape, baseline.shape)
                        self.assertEqual(candidate.tobytes(), baseline.tobytes())
                self.assertLessEqual(pool.peak, budget)
                self.assertEqual(pool.active, 0)
                self.assertGreater(pool.reused if budget else pool.bypassed, 0)

    @skipUnless(all(item.path.is_file() for item in PP_OCRV5),
                "requires the local SDK and both offline PP-OCRv5 weights")
    def test_real_worker_lines_and_dimensions(self):
        """Compare real text, scores and boxes on the same local generated input."""
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        cv2.putText(image, "TEST 2026", (130, 440), cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 255, 255), 6)
        with TemporaryDirectory() as folder:
            source = str(Path(folder) / "test.png")
            trace = Path(folder) / "trace.jsonl"
            self.assertTrue(cv2.imwrite(source, image))
            expected = pp_ocr_worker._read(pp_ocr_worker._model(), cv2, source, 1920, 1080)
            self.assertTrue(expected)
            os.environ.update(AC13_TRACE=str(trace), AC13_BUFFERS="1", AC13_REC_BATCH="6")
            engine = pp_ocr_worker._model()
            for _ in range(2):
                self.assertEqual(pp_ocr_worker._read(engine, cv2, source, 1920, 1080), expected)
            os.environ.update(AC13_DET_MAX="1280")
            reduced = pp_ocr_worker._model()
            self.assertTrue(pp_ocr_worker._read(reduced, cv2, source, 1920, 1080))
            rows = [json.loads(row) for row in trace.read_text().splitlines()]
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["det_shape"], [1, 3, 1088, 1920])
        self.assertGreater(rows[1]["pool_reused"], 0)
        self.assertEqual(rows[2]["det_shape"], [1, 3, 704, 1280])
        self.assertGreater(rows[2]["read_ms"], 0)
