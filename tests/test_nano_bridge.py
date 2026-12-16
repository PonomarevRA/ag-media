"""Test the optional single-stream MPS boundary independently of client scheduling."""
import os
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

try:
    import numpy as np
except ImportError:
    np = None
else:
    from voice_studio.vision import nano_hybrid as hybrid
    from voice_studio.vision.nano_gpu import NanoGPU


@unittest.skipIf(np is None, "Requires NumPy")
class DeviceContractTests(unittest.TestCase):
    """Check opt-in, qualification and loss-of-device recovery without Metal."""

    @patch.dict(os.environ, {"AG_MEDIA_GPU_BRIDGE": "1"})
    def test_failed_qualification_selects_v9(self):
        """An old native library must leave the existing bridge available."""
        net = Mock(backend="mps")
        with patch("voice_studio.vision.nano_bridge.DeviceBridge", side_effect=AttributeError), \
                patch.object(hybrid, "MetalStream"), patch.object(hybrid.HybridGPU, "_qualify"):
            stream = hybrid.HybridGPU(net, Path(__file__))
        stats = stream.stats()
        self.assertTrue(stats["active"])
        self.assertFalse(stats["device_bridge"])
        self.assertEqual(stats["bridge_fallback"], "AttributeError")

    @patch.dict(os.environ, {"AG_MEDIA_GPU_BRIDGE": "1"})
    def test_failure_discards_partially_written_maps(self):
        """A failed batch and every later one must use the complete GPU route."""
        net = Mock(backend="mps")
        with patch("voice_studio.vision.nano_bridge.DeviceBridge") as factory:
            stream = hybrid.HybridGPU(net, Path(__file__))
        bridge = factory.return_value
        x = np.zeros(hybrid.INPUT, np.float32)
        self.assertIs(stream.packed(x), net.packed_from_device.return_value)
        stream.reset()
        bridge.reset.assert_called_once()
        bridge.encode.side_effect = RuntimeError("device")
        for _ in range(2):
            self.assertIs(stream.packed(x), net.packed.return_value)
        self.assertEqual(bridge.encode.call_count, 2)
        self.assertEqual(stream.stats()["fallback_batches"], 2)
        self.assertFalse(stream.stats()["active"])


@unittest.skipUnless(np is not None and os.getenv("AG_MEDIA_V9_REAL") == "1"
                     and os.getenv("AG_MEDIA_NANOGPU_REAL") == "1", "Requires real Metal and MPS")
class RealDeviceTests(unittest.TestCase):
    """Check both sparse and complete dispatches against fresh, independent graphs."""

    @patch.dict(os.environ, {"AG_MEDIA_GPU_BRIDGE": "1"})
    def test_device_batch_reuse(self):
        """Preserve seam edits, repeats, caller refills and shot boundaries across size changes."""
        from voice_paths import model_path
        path = model_path("vision", "nanodet.onnx")
        net = NanoGPU(path, backend="mps")
        stream = hybrid.HybridGPU(net, path)
        self.assertTrue(stream.stats()["device_bridge"], stream.stats())
        ref = hybrid.MetalStream(path)
        rng = np.random.default_rng(715)
        x = rng.uniform(-1, 1, hybrid.INPUT).astype(np.float32)
        frames = [x.copy()]
        for row, col in ((31, 31), (32, 32), (64, 63), (383, 384), (0, 0), (415, 415)):
            x[0, :, row, col] += .25
            frames.append(x.copy())
        frames.append(x.copy())
        batch = np.concatenate(frames)
        transient = np.ndarray(batch.shape, np.float32, buffer=bytearray(batch.nbytes + 1), offset=1)
        transient[:] = batch
        self.assertFalse(transient.flags.aligned)
        first = stream.packed(transient)
        transient.fill(0)
        features = stream.device.maps.clone()
        second = stream.packed(x)
        stream.reset()
        fresh = stream.packed(x)
        expected = net.packed(batch).cpu().numpy()
        np.testing.assert_allclose(first.cpu().numpy(), expected, atol=1e-4, rtol=1e-4)
        np.testing.assert_array_equal(second.cpu().numpy(), fresh.cpu().numpy())
        host = features.cpu().numpy()
        for index, frame in enumerate(frames):
            # Undo the shader's fused shuffle before comparing with the v9 NCHW ABI.
            maps = host[index].reshape(58, 2, 52, 52).transpose(1, 0, 2, 3)
            np.testing.assert_allclose(maps.reshape(hybrid.FEATURES), ref.run(frame), atol=5e-5, rtol=2e-5)
        stats = stream.stats()
        self.assertEqual((stats["device_batches"], stats["bridge_bytes"]), (3, 0))
        self.assertEqual((stats["device_full"], stats["device_partial"], stats["repeats"]), (2, 6, 2))
        self.assertEqual(stats["fallback_batches"], 0)
