"""Guard the optional NanoDet GPU provider and check its real per-frame outputs."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None
else:
    from voice_studio.vision import nano_gpu as gpu


@unittest.skipIf(np is None, "NumPy is optional outside the vision runtime")
class NanoGPUTests(unittest.TestCase):
    """Contract tests require neither a graphics device nor PyTorch."""

    def test_reject_wrong_model_and_cpu_fallback(self):
        """Fail closed before importing torch or interpreting an unknown export."""
        with self.assertRaisesRegex(ValueError, "Unknown NanoDet export"):
            gpu.NanoGPU(Path(__file__))
        with self.assertRaisesRegex(ValueError, "Unsupported GPU backend"):
            gpu.NanoGPU(Path(__file__), backend="cpu")
        with patch.dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="1"):
            with self.assertRaisesRegex(RuntimeError, "fallback"):
                gpu._TorchBody([], "mps")

    def test_input_validation(self):
        """Guard the fixed layout, batch bound and finite input requirement."""
        x = np.zeros((1, 3, 416, 416), dtype=np.float32)
        gpu._check(x)
        for invalid in (x[0], x[:0], x.astype(np.float16), x[:, :, :, ::-1],
                        np.empty((9, 3, 416, 416), dtype=np.float32)):
            with self.assertRaises(ValueError):
                gpu._check(invalid)
        x[0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            gpu._check(x)

    def test_head_order(self):
        """Unpack all three scales in the decoder's confidence, box order."""
        raw = np.arange(2 * 3549 * 112, dtype=np.float32).reshape(2, 3549, 112)
        heads = gpu._unpack(raw)
        self.assertEqual(len(heads), 6)
        for i, (lo, hi) in enumerate(((0, 2704), (2704, 3380), (3380, 3549))):
            np.testing.assert_array_equal(heads[2 * i], raw[:, lo:hi, :80])
            np.testing.assert_array_equal(heads[2 * i + 1], raw[:, lo:hi, 80:])
        raw[1, -1, -1] = np.inf
        with self.assertRaises(ValueError):
            gpu._unpack(raw)

    @unittest.skipUnless(os.getenv("AG_MEDIA_NANOGPU_REAL") == "1", "Requires installed GPU and weights")
    def test_device_vs_original_onnx(self):
        """Compare every frame and level to single-image ONNX, including batch changes."""
        from voice_paths import model_path
        from voice_studio.vision.portable_nano import create_session, run
        weights = model_path("vision", "nanodet.onnx")
        reference = create_session(weights, "CPUExecutionProvider")
        detector = gpu.NanoGPU(weights)
        self.assertEqual(detector.validation["convolutions"], 73)
        self.assertTrue(all(layer[0].device.type == detector.backend for layer in detector._body.layers))
        rng = np.random.default_rng(739)
        for n in (1, 4, 8, 2):
            batch = rng.uniform(-2, 2, (n, 3, 416, 416)).astype(np.float32)
            results = detector.heads(batch)
            for i in range(n):
                expected = run(reference, batch[i:i + 1])
                for output, target in zip(results, expected, strict=True):
                    self.assertEqual(output.shape[0], n)
                    np.testing.assert_allclose(output[i:i + 1], target, rtol=1e-4, atol=1e-4)
