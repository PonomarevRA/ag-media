"""Exercise the v9 frontier, GPU continuation, reset and full-route recovery."""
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
class ContractTests(unittest.TestCase):
    """Fallback and tensor validation need no accelerator."""

    def test_other_backends_use_whole_graph(self):
        """Do not attempt to initialize Metal on another device."""
        net = Mock(backend="cuda")
        with patch.object(hybrid, "MetalStream") as load:
            stream = hybrid.HybridGPU(net, Path(__file__))
            load.assert_not_called()
        x = np.zeros(hybrid.INPUT, np.float32)
        self.assertIs(stream.packed(x), net.packed.return_value)
        self.assertEqual(stream.stats()["fallback_batches"], 1)
        self.assertFalse(stream.stats()["active"])
        with self.assertRaises(ValueError):
            stream.packed(x[0])
        net.packed.assert_called_once()

    def test_unavailable_or_failed_native_provider(self):
        """Missing library or lost device must recompute the current batch on the full net."""
        net = Mock(backend="mps")
        with patch.object(hybrid, "MetalStream", side_effect=OSError):
            stream = hybrid.HybridGPU(net, Path(__file__))
            self.assertEqual(stream.stats()["fallback"], "OSError")
        with patch.object(hybrid, "MetalStream"), patch.object(hybrid.HybridGPU, "_qualify"):
            stream = hybrid.HybridGPU(net, Path(__file__))
            stream.stream.lib.nano_run.return_value = 5
            x = np.zeros(hybrid.INPUT, np.float32)
            self.assertIs(stream.packed(x), net.packed.return_value)
            self.assertEqual(stream.stats()["fallback"], "RuntimeError")
            self.assertIsNone(stream.maps)
            self.assertIsNone(stream.stream)
            net.packed_from_features.assert_not_called()

    def test_invalid_frontier(self):
        """Reject other exports, bad layouts and nonfinite maps before dispatch."""
        net = NanoGPU.__new__(NanoGPU)
        x = np.zeros(hybrid.FEATURES, np.float32)
        for bad in (x[0], x[:0], x[:, :, ::-1], x.astype(np.float16)):
            with self.assertRaises(ValueError):
                net.packed_from_features(bad)
        x[0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            net.packed_from_features(x)


@unittest.skipUnless(np is not None and os.getenv("AG_MEDIA_V9_REAL") == "1"
                     and os.getenv("AG_MEDIA_NANOGPU_REAL") == "1", "Requires real Metal and MPS")
class RealHybridTests(unittest.TestCase):
    """Check real sparse chains against fresh complete-v9 and MPS calculations."""

    @classmethod
    def setUpClass(cls):
        """Keep the exact same GPU tensors throughout the tests."""
        from voice_paths import model_path
        cls.path = model_path("vision", "nanodet.onnx")
        cls.net = NanoGPU(cls.path, backend="mps")

    def test_seams_repeats_reset_and_batching(self):
        """Verify sparse execution even on devices where the timer prefers full dispatches."""
        strategy = hybrid.HybridGPU(self.net, self.path)
        self.assertTrue(strategy.stats()["active"], strategy.stats())
        ref = hybrid.MetalStream(self.path)
        x = np.random.default_rng(53).uniform(-1, 1, hybrid.INPUT).astype(np.float32)
        strategy.packed(x)
        frames = []
        for i, (y, col) in enumerate(((0, 0), (31, 31), (32, 32), (63, 64),
                                      (384, 383), (415, 415), (24, 0))):
            x[0, i % 3, y, col] += .25
            frames.append(x.copy())
        frames.append(x.copy())
        batch = np.concatenate(frames)
        with patch.object(strategy.timing, "plan", return_value="partial"):
            actual = strategy.packed(batch)
        self.assertEqual(actual.device.type, "mps")
        self.assertEqual(tuple(actual.shape), (8, 3549, 112))
        self.assertEqual(strategy.stats()["partial_runs"], 7)
        self.assertEqual(strategy.stats()["repeats"], 1)
        self.assertEqual(strategy.stats()["suffix_batches"], 2)
        self.assertEqual(strategy.stats()["fallback_batches"], 0)
        for i, frame in enumerate(frames):
            fresh = ref.run(frame)
            np.testing.assert_array_equal(strategy.maps[i:i+1], fresh)
        expected = self.net.packed(batch).cpu().numpy()
        np.testing.assert_allclose(actual.cpu().numpy(), expected, atol=1e-4, rtol=1e-4)
        # Recover the last row from the previous batch into slot zero.
        repeated = strategy.packed(x)
        self.assertEqual(strategy.stats()["repeats"], 2)
        strategy.reset()
        after = strategy.packed(x)
        self.assertEqual(strategy.stats()["full_runs"], 2)
        np.testing.assert_array_equal(after.cpu().numpy(), repeated.cpu().numpy())

    def test_adaptive_probes(self):
        """Both paths must run on the first two local edits and publish a complete batch."""
        strategy = hybrid.HybridGPU(self.net, self.path)
        frames = np.zeros((4, 3, 416, 416), np.float32)
        frames[:, 0, 35, 35] = np.arange(4, dtype=np.float32)
        actual = strategy.packed(frames).cpu().numpy()
        np.testing.assert_allclose(actual, self.net.packed(frames).cpu().numpy(), atol=1e-4, rtol=1e-4)
        stats = strategy.stats()
        self.assertEqual((stats["timing_probe"], stats["candidates"], stats["suffix_batches"]), (2, 3, 1))
        copies = stats["partial_runs"] + stats["full_runs"] + len(frames)
        self.assertEqual(stats["bridge_bytes"], copies * np.prod(hybrid.FEATURES) * 4)
