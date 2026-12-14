"""Ordered batch tests using tiny frames and the installed Studio vision runtimes."""
from contextlib import contextmanager
import os
from pathlib import Path
import sys
import tempfile
from threading import get_ident
from time import sleep
import unittest
from unittest.mock import patch

from voice_paths import model_path
from voice_studio.core.optional_runtime import runtime_path, runtime_ready


@contextmanager
def vision_imports():
    """Temporarily use the same OpenCV and NumPy wheels as Studio workers."""
    sys.path.insert(0, str(runtime_path("vision")))
    try:
        yield
    finally:
        sys.path.pop(0)


@unittest.skipUnless(runtime_ready("vision"), "Requires the Studio vision runtime")
class FrameBatchTests(unittest.TestCase):
    """Ensure every source frame and primary model view survives batching."""

    @classmethod
    def setUpClass(cls):
        """Load the selected Studio worker with its optional dependencies."""
        with vision_imports():
            import cv2
            import numpy as np
            from voice_studio.workers import light_asd_worker
            from voice_studio.vision import frame_batch, scene_objects, adaptive_faces
        cls.cv = cv2
        cls.np = np
        cls.worker = light_asd_worker
        cls.batch = frame_batch
        cls.objects = scene_objects
        cls.frame = adaptive_faces.ScanFrame

    def setUp(self):
        """Keep event logs and runtime choices independent of the launch environment."""
        self.enterContext(patch.dict(os.environ, AG_MEDIA_PILOT="1", AG_MEDIA_PILOT_EVENTS=""))
        os.environ.pop("VOICE_YUNET_WORKERS", None)

    def test_duplicates_order_and_private_buffers(self):
        """Delay one inference, repeat pixels, change one byte and cross a cut."""
        calls = []
        np = self.np

        class Detector:
            def __init__(self):
                """Remember which thread owns the model."""
                self.owner = get_ident()

            def detect(self, image):
                """Force the first job to complete after other frames."""
                if self.owner != get_ident():
                    raise RuntimeError("cross-thread detector")
                marker = int(image[0, 0, 0])
                calls.append(marker)
                if marker == 1:
                    sleep(.015)
                return None, np.array([marker])

        samples = []
        for i, marker in enumerate((1, 2, 2, 2, 2, 3, 5, 6, 8)):
            image = np.zeros((8, 8, 3), dtype=np.uint8)
            image[0, 0, 0] = marker
            samples.append(self.frame(i, image, i == 4, False, image[..., 0]))
        with patch.object(self.batch, "batch_width", return_value=2):
            stream = self.worker.detect_source_frames(iter(samples), Detector, "dense")
            for i, (frame, output, measured) in enumerate(stream):
                self.assertEqual(frame.number, i)
                self.assertEqual(output[0], frame.color[0, 0, 0])
                self.assertTrue(measured)
                output[0] = 100
        self.assertEqual(i + 1, len(samples))
        self.assertCountEqual(calls, (1, 2, 2, 3, 5, 6, 8))

    def test_real_detector_parity(self):
        """Compare full and tiled NanoDet, weak proposals, missing input and a partial final batch."""
        photo = runtime_path("mediapipe") / "matplotlib/mpl-data/sample_data/grace_hopper.jpg"
        weights = model_path("vision", "nanodet.onnx")
        if not photo.is_file() or not weights.is_file():
            self.skipTest("Missing local sample or weights")
        frame = self.cv.imread(str(photo))
        samples = [dict(objects=True, shot=1, sectors=True),
                   dict(objects=True, shot=1, sectors=False),
                   dict(supplementalOnly=True), dict(objects=True, shot=2, sectors=False)]
        request = dict(samples=samples, objectSampling="baseline")
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            self.cv.imwrite(str(folder / "0000.jpg"), frame)
            self.cv.imwrite(str(folder / "0001.jpg"), self.cv.flip(frame, 1))
            output = []
            for width in (1, 2):
                result = []
                detector = self.objects.ObjectDetector(weights, reuse_views=True)
                with patch.object(self.batch, "batch_width", return_value=width):
                    for index, sample, _, image, _ in self.batch.scene_samples(folder, request, detector, set(), True):
                        proposals = None
                        if image is not None:
                            proposals = detector.detect_with_tracking(image, sectors=sample["sectors"])
                            self.assertFalse(detector.prepared)
                        result.append((index, proposals))
                output.append(result)
            self.assertEqual(output[0], output[1])
            self.assertEqual([r[0] for r in output[1]], [0, 1, 3])
            self.assertIsNone(output[1][-1][1])
            self.assertTrue(any(output[1][0][1]))

    def test_real_yunet_parity(self):
        """Require bit-identical coordinates, landmarks and scores on actual weights."""
        photo = runtime_path("mediapipe") / "matplotlib/mpl-data/sample_data/grace_hopper.jpg"
        weights = model_path("vision", "yunet.onnx")
        if not photo.is_file() or not weights.is_file():
            self.skipTest("Missing local sample or weights")
        image = self.cv.imread(str(photo))
        height, width = image.shape[:2]

        def create():
            """Construct a detector with the same dense-mode thresholds."""
            return self.cv.FaceDetectorYN.create(str(weights), "", (width, height), .78, .30, 500)

        frames = [image, image.copy(), self.cv.flip(image, 1)]
        samples = [self.frame(i, f, i == 0, False, f[..., 0]) for i, f in enumerate(frames)]
        base = create()
        expected = [base.detect(f)[1] for f in frames]
        self.assertIsNotNone(expected[0])
        actual = list(self.worker.parallel_detections(samples, create, workers=2, reuse_identical=True))
        self.assertEqual(len(actual), len(expected))
        for (_, detections, _), ref in zip(actual, expected):
            self.np.testing.assert_array_equal(detections, ref)

    def test_bundle_ocr_bad_crop_retries_only_missing(self):
        """Keep valid Vision rows and ask the stock CLI to recover the bad crop alone."""
        from voice_studio import inference_pilot
        from voice_studio.vision import scene_ocr
        jobs = [(1, "one"), (2, "two"), (3, "three")]
        row = dict(text="test", score=.81, box=[0, .1, .2, .5])
        invalid = [[row], [dict(row, score=float("nan"))], []]
        with patch.object(scene_ocr.sys, "platform", "darwin"), \
                patch.dict(os.environ, VOICE_SCENE_OCR="auto"), \
                patch.object(inference_pilot, "bundled_helper", return_value="bundle", create=True), \
                patch.object(scene_ocr, "vision_binary", return_value="stock") as stock, \
                patch.object(scene_ocr, "vision_batches", side_effect=[invalid, [[row]]]) as run:
            result = scene_ocr.native_readings(jobs, 2, True, False)
            self.assertEqual(result, [[row], [row], []])
            self.assertEqual(run.call_args_list[1].args, ("stock", [jobs[1]], 2))
            self.assertLessEqual(run.call_args_list[1].kwargs["timeout"], 40)
            stock.assert_called_once_with(compile_missing=True)

    def test_ocr_preserves_tesseract_override(self):
        """An explicit alternative OCR provider must bypass the bundled helper."""
        from voice_studio import inference_pilot
        from voice_studio.vision import scene_ocr
        with patch.dict(os.environ, VOICE_SCENE_OCR="tesseract"), \
                patch.object(inference_pilot, "bundled_helper", create=True) as helper:
            self.assertIsNone(scene_ocr.native_readings([(1, "one")], 1, False, False))
            helper.assert_not_called()
