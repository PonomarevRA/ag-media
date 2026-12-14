"""Verify actual YuNet tensor inputs, stock output parity and safe fallback."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from voice_paths import model_path
from voice_studio.core.optional_runtime import runtime_path, runtime_ready


@unittest.skipUnless(runtime_ready("vision"), "Requires the Studio vision runtime")
class YuNetTensorTests(unittest.TestCase):
    """Check native OpenCV batches with the installed face network."""

    @classmethod
    def setUpClass(cls):
        """Use the Studio runtime without changing import paths for later tests."""
        sys.path.insert(0, str(runtime_path("vision")))
        try:
            from voice_studio.vision import yunet_tensor, adaptive_faces
            from voice_studio.workers import light_asd_worker
            cls.y = yunet_tensor
            cls.frame = adaptive_faces.ScanFrame
            cls.worker = light_asd_worker
            cls.weights = model_path("vision", "yunet.onnx")
        finally:
            sys.path.pop(0)

    def inputs(self):
        """Include non-aligned shapes, a blank, two faces and a repeated frame."""
        path = runtime_path("mediapipe") / "matplotlib/mpl-data/sample_data/grace_hopper.jpg"
        if not path.is_file() or not self.weights.is_file() or self.y.EXPF is None:
            self.skipTest("Missing local sample, model or native expf")
        cv, np = self.y.cv2, self.y.np
        face = cv.resize(cv.imread(str(path)), (180, 218))
        blank = np.zeros_like(face)
        left = np.hstack((face, blank))
        pair = np.hstack((face, cv.flip(face, 1)))
        return [left, np.zeros_like(left), pair, cv.flip(left, 1), left.copy()]

    def create(self):
        """Reproduce Studio thresholds for the unpadded image."""
        return self.y.cv2.FaceDetectorYN.create(str(self.weights), "", (360, 218), .78, .30, 500)

    def test_batch_and_partial(self):
        """Observe one real forward per batch and compare all fifteen output columns."""
        images = self.inputs()
        net = self.y.YuNetTensor(self.weights, 3)
        real = net.net
        shapes = []

        class Spy:
            """Record inputs and delegate all computations to the actual network."""

            def setInput(self, blob):
                """Capture NCHW and verify that the padded margin is zero."""
                shapes.append(blob.shape)
                assert not blob[:, :, 218:, :].any()
                assert not blob[:, :, :, 360:].any()
                real.setInput(blob)

            def forward(self, names):
                """Evaluate all heads at once."""
                return real.forward(names)

        net.net = Spy()
        actual = net.detect(images[:3])
        storage = net.blob
        actual.extend(net.detect(images[3:]))
        self.assertIs(storage, net.blob)
        self.assertEqual(shapes, [(3, 3, 224, 384), (2, 3, 224, 384)])
        self.assertIsNone(actual[1])
        self.assertEqual(actual[2].shape, (2, 15))
        ref = self.create()
        for image, row in zip(images, actual, strict=True):
            self.y.np.testing.assert_array_equal(row, ref.detect(image)[1])

    def test_corrupt_batch_retries_in_order(self):
        """Recompute a failed or divergent batch without dropping frames."""
        images = self.inputs()
        frames = [self.frame(i, f, i == 0, False, f[..., 0]) for i, f in enumerate(images)]
        ref = self.create()
        expected = [ref.detect(f)[1] for f in images]
        for failure in (ValueError("incompatible heads"), lambda data: [None] * len(data)):
            with patch.object(self.y.YuNetTensor, "detect", side_effect=failure):
                actual = list(self.y.tensor_detections(frames, self.weights, self.create, workers=2, width=3))
            self.assertEqual([frame.number for frame, _, _ in actual], list(range(len(frames))))
            for (_, row, measured), target in zip(actual, expected, strict=True):
                self.assertTrue(measured)
                self.y.np.testing.assert_array_equal(row, target)

    def test_shape_and_nan_guards(self):
        """Reject an invalid head before it can mix results across images."""
        np = self.y.np
        outputs = [np.zeros((1, 16, 1), np.float32)] * 12
        with self.assertRaises(ValueError):
            self.y.split_heads(outputs, (2, 3, 32, 32))
        outputs[0] = np.full((1, 32, 1), np.nan, np.float32)
        with self.assertRaisesRegex(ValueError, "activation"):
            self.y.split_heads(outputs, (2, 3, 32, 32))

    def test_profile_and_rollback(self):
        """Bind approval to the model, CV version, host, image size and worker budget."""
        y = self.y
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, AG_MEDIA_PILOT_HOME=temp, AG_MEDIA_YUNET_TENSOR="auto"))
        self.enterContext(patch.object(y, "EXPF", object()))
        self.enterContext(patch.object(y.policy, "digest", return_value=y.YUNET_SHA256))
        self.enterContext(patch.object(y.policy, "host", return_value="current"))
        data = dict(schema=1, host="current", cv=y.cv2.__version__, weights=y.YUNET_SHA256,
                    widths={"360x640-3": 3})
        path = Path(temp, "yunet.json")
        path.write_text(json.dumps(data))
        self.assertEqual(y.selected_width(self.weights, 3, (360, 640)), 3)
        self.assertEqual(y.selected_width(self.weights, 2, (360, 640)), 0)
        self.assertEqual(y.selected_width(self.weights, 3, (640, 360)), 0)
        path.write_text(json.dumps(dict(data, host="old")))
        self.assertEqual(y.selected_width(self.weights, 3, (360, 640)), 0)
        os.environ["AG_MEDIA_YUNET_TENSOR"] = "1"
        self.assertEqual(y.selected_width(self.weights, 3, (360, 640)), 3)
        with patch.object(y.policy, "digest", return_value="different"):
            self.assertEqual(y.selected_width(self.weights, 3, (360, 640)), 0)
        os.environ["AG_MEDIA_YUNET_TENSOR"] = "0"
        self.assertEqual(y.selected_width(self.weights, 3, (360, 640)), 0)

    def test_exact_repeat_across_batches(self):
        """Resume from the preceding slot for runs longer than a full queue."""
        left, blank, *_ = self.inputs()
        frames = [blank] + [left] * 11
        samples = [self.frame(i, f, i in (0, 10), False, f[..., 0]) for i, f in enumerate(frames)]
        ref = self.create().detect(left)[1]
        with patch.object(self.y.policy, "event") as event:
            stream = self.y.tensor_detections(samples, self.weights, self.create, workers=2, width=2)
            for i, (frame, row, _) in enumerate(stream):
                self.assertEqual(frame.number, i)
                if i == 0:
                    self.assertIsNone(row)
                else:
                    self.y.np.testing.assert_array_equal(row, ref)
                    row.fill(0)
            self.assertEqual(i, len(samples) - 1)
            self.assertEqual(event.call_args.kwargs["identical"], 9)
            self.assertEqual(event.call_args.kwargs["fallback"], 0)

    def test_worker_hook_and_override(self):
        """Use tensor jobs only for dense scans with the qualified built-in model."""
        from voice_studio.vision import frame_batch
        from voice_studio.core import media_resources
        y = self.y
        images = self.inputs()
        frames = [self.frame(i, f, i == 0, False, f[..., 0]) for i, f in enumerate(images)]
        self.enterContext(patch.dict(os.environ, AG_MEDIA_PILOT="1", AG_MEDIA_YUNET_TENSOR="1"))
        self.enterContext(patch.object(frame_batch, "batch_width", return_value=2))
        self.enterContext(patch.object(media_resources, "resource_override", return_value=2))
        event = self.enterContext(patch.object(y.policy, "event"))
        for replacement in (False, True):
            with patch.object(self.worker, "is_replacement", return_value=replacement):
                stream = self.worker.detect_source_frames(
                    iter(frames), self.create, "dense", weights=self.weights, size=(360, 218))
                result = list(stream)
                self.assertEqual(len(result), len(images))
                self.assertEqual(event.call_args.args[0], "yunet_batch" if replacement else "yunet_tensor")
                if not replacement:
                    self.assertEqual(event.call_args.kwargs["batches"], 3)
                    self.assertEqual(event.call_args.kwargs["fallback"], 0)
