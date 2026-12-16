"""Verify the real NanoDet NCHW path and scalar recovery on Studio's own models."""

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import call, patch

from voice_paths import model_path
from voice_studio.core.optional_runtime import runtime_path, runtime_ready


@unittest.skipUnless(runtime_ready("vision"), "Requires the Studio vision runtime")
class NanoTensorTests(unittest.TestCase):
    """Use the installed graph, including its real Resize and Reshape constants."""

    @classmethod
    def setUpClass(cls):
        """Load the native worker runtime without changing global dependency paths."""
        sys.path.insert(0, str(runtime_path("vision")))
        try:
            import cv2
            import numpy as np
            from voice_studio.vision import frame_batch, nano_tensor, scene_objects
        finally:
            sys.path.pop(0)
        cls.cv = cv2
        cls.np = np
        cls.frame_batch = frame_batch
        cls.nano = nano_tensor
        cls.objects = scene_objects
        cls.weights = model_path("vision", "nanodet.onnx")
        if not cls.weights.is_file():
            raise unittest.SkipTest("Requires Studio NanoDet")
        cls.addClassCleanup(cv2.setNumThreads, cv2.getNumThreads())
        cv2.setNumThreads(1)

    def setUp(self):
        """Isolate telemetry and request explicit 2-way graph specialization."""
        self.enterContext(patch.dict(os.environ, AG_MEDIA_PILOT="1", AG_MEDIA_PILOT_EVENTS="",
                                     AG_MEDIA_NANODET_BATCH="2"))
        self.detector = self.objects.ObjectDetector(self.weights)
        rng = self.np.random.default_rng(42)
        self.frames = [rng.integers(0, 256, (h, w, 3), dtype=self.np.uint8)
                       for h, w in [(310, 640), (640, 310), (416, 416), (375, 888)]]

    def test_six_raw_heads(self):
        """Compare every unrounded float including padded areas and mixed geometries."""
        scratch = self.objects.DetectorInputScratch()
        views = [self.objects.resize_view(frame) for frame in self.frames]
        expected = []
        for view in views:
            h, w = view.shape[:2]
            side = self.objects.SIDE
            self.detector.net.setInput(scratch.prepare(view, (side - w) // 2, (side - h) // 2))
            expected.append(self.detector.net.forward(self.detector.outputs))
        for size in (2, 4):
            tensor = self.nano.NanoTensor(self.detector.fork(), size)
            heads = tensor.forward(views[:size])
            self.assertEqual(tensor.calls, 1)
            self.assertEqual(len(heads), 6)
            for i in range(size):
                for observed, reference in zip(heads, expected[i]):
                    self.np.testing.assert_array_equal(observed[i:i + 1], reference)

    def test_unknown_export_falls_back_once(self):
        """An unrecognized digest must never reach batched OpenCV."""
        entries = [(frame, False, self.objects.PROPOSAL_SCORE) for frame in self.frames]
        expected = [self.detector.prepare_views(*entry) for entry in entries]
        tensor = self.nano.NanoTensor(self.detector.fork(), 2)
        with patch.object(self.nano, "MODEL_SHA", "unrecognized"), \
                patch.object(self.nano.inference_pilot, "event") as event:
            actual = tensor.prepare(entries)
        self.assertTrue(tensor.failed)
        self.assertEqual(tensor.calls, 0)
        self.assertEqual(tensor.detector.model_runs, 4)
        event.assert_called_once_with("nanodet_fallback", reason="ValueError")
        for group, reference in zip(actual, expected):
            self.assertEqual(group[0][1:], reference[0][1:])

    def test_scene_queue(self):
        """Two whole batches and one scalar tail survive holes and a supplemental frame."""
        detector = self.detector
        samples = [dict(objects=True, shot=1, sectors=False) for _ in range(7)]
        samples.insert(2, dict(supplementalOnly=True))
        samples[6]["objects"] = False
        request = dict(samples=samples, objectSampling="baseline")
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            indices = [0, 1, 3, 4, 5, 6, 7]
            for i in indices:
                if i != 5:
                    self.cv.imwrite(str(folder / f"{i:04}.jpg"), self.frames[i % 4])
            with patch.object(self.frame_batch, "batch_width", return_value=2), \
                    patch.object(self.nano.inference_pilot, "event") as event:
                seen = []
                for i, sample, _, image, _ in self.frame_batch.scene_samples(
                        folder, request, detector, set(), True):
                    seen.append(i)
                    self.assertEqual(image is None, i == 5)
                    if i not in (5, 6):
                        self.assertEqual(len(detector.prepared), 1)
                        detector.detect_with_tracking(image, sectors=False)
                    self.assertEqual(detector.prepared, [])
            self.assertEqual(seen, indices)
            # A device may emit a separate Metal calibration event on the first batch.
            batches = [item for item in event.call_args_list if item.args[0] == "nanodet_batch"]
            self.assertEqual(batches, [call("nanodet_batch", workers=2, prepared_views=5,
                                            tensor_width=2, tensor_calls=2)])
