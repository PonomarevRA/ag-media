"""Check native tile coverage, state lifetime and GPU equivalence to a fresh full pass."""
import os
import unittest
from unittest.mock import Mock

try:
    import numpy as np
except ImportError:
    np = None
else:
    from voice_studio.vision.nano_features import FEATURES, INPUT
    from voice_studio.vision.nano_metal import MetalFeatures, MetalStream, TILES, _filters, _bucket
    from voice_studio.vision.nano_timing import NanoTiming


@unittest.skipIf(np is None, "requires NumPy")
class SafetyTests(unittest.TestCase):
    """Exercise provider-independent error handling on other platforms."""

    def test_cost_buckets(self):
        """Probe small batches together. Avoid measuring both paths for near-full inputs."""
        self.assertEqual([_bucket(n) for n in (1, 10, 11, 158, 159, 169)], [1, 1, 2, 15, 16, 16])

    def test_hash_guard(self):
        """Never interpret an unknown graph as these kernels' filters."""
        with self.assertRaises(ValueError):
            _filters(b"unknown export")

    def test_reject_mismatch_and_force_full_recovery(self):
        """A failed probe cannot serve as an anchor, even for an exact repeat."""
        encoder = MetalFeatures.__new__(MetalFeatures)
        encoder.stream = Mock()
        encoder.timing = NanoTiming()
        encoder.submissions = encoder.tile_count = encoder.diff_ns = encoder.candidates = 0
        encoder.reset()
        data = np.zeros(INPUT, np.float32)
        zero = np.zeros(FEATURES, np.float32)
        encoder.stream.run.side_effect = [zero, zero, zero + 1, zero]
        encoder.stream.changed.return_value = 3
        encoder.encode(data)
        with self.assertRaisesRegex(ValueError, "differs"):
            encoder.encode(data)
        encoder.encode(data)
        self.assertEqual([call.args[1] for call in encoder.stream.run.call_args_list], [TILES, 3, TILES, TILES])
        self.assertEqual(encoder.last_mode, "full")
        data[0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            encoder.encode(data)
        self.assertEqual(encoder.submissions, 4)


@unittest.skipIf(np is None, "requires NumPy")
@unittest.skipUnless(os.getenv("AG_MEDIA_V9_REAL") == "1", "requires Metal and NanoDet")
class DeviceTests(unittest.TestCase):
    """Validate with the real ONNX weights and Metal device, without using user recordings."""

    @classmethod
    def setUpClass(cls):
        """Keep the model path local to real-device checks."""
        from voice_paths import model_path
        cls.weights = model_path("vision", "nanodet.onnx")

    def test_gpu_seams_and_dirty_sets(self):
        """Chain partial updates across all seams without refreshing the incremental maps."""
        sparse = MetalStream(self.weights)
        full = MetalStream(self.weights)
        data = np.zeros(INPUT, np.float32)
        with self.assertRaises(RuntimeError):
            sparse.run(data, 1)
        sparse.run(data)
        self.assertEqual(sparse.changed(data), 0)
        data[0, 0, 0, 0] = -0.
        self.assertEqual(sparse.changed(data), 1)
        sparse.run(data, 1)
        edges = [0, 1, 415] + [x + d for x in range(32, 416, 32) for d in (-9, -8, -7, -1, 0)]
        for index, y in enumerate(edges):
            prior = data.copy()
            for x in (y, edges[-index-1]):
                data[0, index % 3, y, x] += (index + 1) / 10
            changed = data.view(np.uint32) != prior.view(np.uint32)
            expected = []
            for i in range(TILES):
                top, left = i // 13 * 32, i % 13 * 32
                if changed[:, :, max(0, top-8):top+32, max(0, left-8):left+32].any():
                    expected.append(i)
            count = sparse.changed(data)
            self.assertEqual(sparse.tiles[:count].tolist(), expected)
            self.assertTrue(np.array_equal(sparse.run(data, count), full.run(data)))
        sparse.tiles[:2] = [1, 1]
        with self.assertRaises(RuntimeError):
            sparse.run(data, 2)

    def test_stream_reset_and_input_ownership(self):
        """The caller can recycle its input buffer and keep earlier output views."""
        enc = MetalFeatures(self.weights)
        data = np.zeros(INPUT, np.float32)
        first = enc.encode(data)
        snapshot = first.copy()
        self.assertFalse(first.flags.writeable)
        for i in range(6):
            data[0, 1, 60, 60] += .5
            enc.encode(data)
        self.assertTrue(np.array_equal(first, snapshot))
        self.assertEqual(enc.stats()["timing_probe"], 2)
        enc.encode(data)
        self.assertEqual(enc.last_mode, "repeat")
        enc.reset()
        enc.encode(data)
        self.assertEqual(enc.last_mode, "full")
        self.assertEqual(enc.stats()["gpu_submissions"], 10)
