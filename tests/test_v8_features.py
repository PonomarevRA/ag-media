"""Cover sparse convolution footprints, fallback and real full-graph equivalence."""
import os
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None
else:
    from voice_studio.vision.nano_features import FEATURES, INPUT, REGIONS, NanoFeatures, cpu_session


@unittest.skipIf(np is None, "Requires NumPy")
class FeatureReuseTests(unittest.TestCase):
    """Exercise the scheduling and buffer contract without loading any local weights."""

    @staticmethod
    def simple_prefix(data):
        """Use a stride-8 operation where every edge depends on halo pixels."""
        height, width = data.shape[2:]
        field = data[:, :1]
        padded = np.pad(field, ((0, 0), (0, 0), (7, 7), (7, 7)))
        result = field[:, :, ::8, ::8].copy()
        for dy in (0, 14):
            for dx in (0, 14):
                result += padded[:, :, dy:dy+height:8, dx:dx+width:8]
        return np.repeat(result, FEATURES[1], axis=1)

    def setUp(self):
        """Supply a deterministic local encoder with exactly the contracted geometry."""
        self.encoder = NanoFeatures.__new__(NanoFeatures)
        self.encoder._run = self.simple_prefix
        self.encoder.partial_enabled = self.encoder._qualify()
        self.assertTrue(self.encoder.partial_enabled)
        self.encoder.reset()
        self.input = np.zeros(INPUT, dtype=np.float32)

    def test_edges_and_seams(self):
        """A one-pixel edit can affect the tile across an internal seam."""
        coverage = np.zeros(FEATURES, np.uint8)
        for output, _, _ in REGIONS:
            coverage[output] += 1
        self.assertTrue((coverage == 1).all())
        self.encoder.encode(self.input)
        for i in (0, 7, 97, 103, 104, 105, 201, 207, 304, 311, 312, 415):
            self.input[0, 0, i, i] += i + 1
            actual = self.encoder.encode(self.input)
            self.assertEqual(self.encoder.last_mode, "partial")
            self.assertLess(self.encoder.last_pixels, INPUT[2] * INPUT[3])
            np.testing.assert_array_equal(actual, self.simple_prefix(self.input))

    def test_shared_outputs_and_reused_input(self):
        """Cache one independent snapshot and allow multiple readers of an old feature map."""
        early = self.encoder.encode(self.input)
        repeated = self.encoder.encode(self.input)
        self.assertTrue(np.shares_memory(early, repeated))
        self.assertEqual((self.encoder.last_mode, self.encoder.last_pixels), ("repeat", 0))
        with self.assertRaises(ValueError):
            repeated[0, 0, 0, 0] = 77
        self.input[0, 0, 104, 104] = 1
        updated = self.encoder.encode(self.input)
        self.assertTrue(updated.any())
        self.assertFalse(early.any())
        self.encoder.reset()
        self.encoder.encode(self.input)
        self.assertEqual(self.encoder.last_mode, "full")

    def test_unreliable_provider(self):
        """Wrong values in tile mode must fail the local qualification."""
        def inaccurate(data):
            """Simulate a shape-sensitive convolution kernel with changed rounding."""
            result = self.simple_prefix(data)
            if data.shape != INPUT:
                result[0, 0, -1, -1] += 1
            return result

        self.encoder._run = inaccurate
        self.assertFalse(self.encoder._qualify())

    def test_incomplete_updates(self):
        """An exception after writing one partial region must not publish a mixed result."""
        original = self.encoder.encode(self.input)
        self.input[0, 0, 103, 103] = 2
        calls = []

        def fail_second(data):
            """Leave a partially written buffer while allowing whole-frame retries."""
            calls.append(data.shape)
            if len(calls) == 2:
                raise RuntimeError("tile unavailable")
            return self.simple_prefix(data)

        with patch.object(self.encoder, "_run", side_effect=fail_second):
            actual = self.encoder.encode(self.input)
        self.assertEqual(calls[-1], INPUT)
        self.assertEqual(self.encoder.last_mode, "full")
        self.assertFalse(self.encoder.partial_enabled)
        self.assertFalse(original.any())
        np.testing.assert_array_equal(actual, self.simple_prefix(self.input))

    def test_dense_and_invalid(self):
        """Refresh on a cut, reject malformed inputs and prevent stale cache writes."""
        self.encoder.encode(self.input)
        self.input[:] = 1
        good = self.encoder.encode(self.input)
        self.assertEqual(self.encoder.last_mode, "full")
        for invalid in (self.input[:, :1], self.input.astype(np.float16), np.full_like(self.input, np.nan)):
            with self.assertRaises(ValueError):
                self.encoder.encode(invalid)
        self.assertTrue(np.shares_memory(self.encoder.encode(self.input), good))

    @unittest.skipUnless(os.getenv("AG_MEDIA_V8_REAL") == "1", "Opt-in ONNX comparison")
    def test_nano_heads(self):
        """Check all six output arrays at the native resolution, corners and tile seams."""
        import onnx
        from voice_paths import model_path
        from voice_studio.vision.portable_nano import run

        weights = model_path("vision", "nanodet.onnx")
        full = cpu_session(onnx.load(weights))
        encoder = NanoFeatures(weights)
        data = np.random.default_rng(34).standard_normal(INPUT, dtype=np.float32)
        partial = 0
        for i in (0, 103, 104, 207, 208, 311, 312, 415):
            data[0, :, i, i] += 1
            features = encoder.encode(data)
            partial += encoder.last_mode == "partial"
            expected, = encoder.encoder.run(None, {"input.1": data})
            np.testing.assert_array_equal(expected, features)
            for reference, actual in zip(run(full, data), encoder.heads(features), strict=True):
                np.testing.assert_array_equal(reference, actual)
        self.assertEqual(partial, 7 if encoder.partial_enabled else 0)

    def test_window_halo(self):
        """Cover both margin directions and edits reaching the last pixel of a sampling cell."""
        from voice_studio.vision.nano_features import WindowFeatures
        for horizontal in (False, True):
            encoder = WindowFeatures.__new__(WindowFeatures)
            encoder.windows = {}
            encoder._run = self.simple_prefix
            encoder.partial_enabled = True
            encoder.reset()
            data = np.zeros(INPUT, np.float32)
            encoder.encode(data)
            for i, expected in enumerate(("window_probe", "window"), start=1):
                region = data if horizontal else data.transpose(0, 1, 3, 2)
                region[:, :, 91:325, :] = i
                actual = encoder.encode(data)
                self.assertEqual(encoder.last_mode, expected)
                np.testing.assert_array_equal(actual, self.simple_prefix(data))
            encoder.reset()
            self.assertIsNone(encoder._features)
            encoder.encode(data)
            self.assertEqual(encoder.last_mode, "full")

    def test_window_reject_rounding(self):
        """Prefer full output and blacklist a provider crop on its first numeric disagreement."""
        from voice_studio.vision.nano_features import WindowFeatures
        encoder = WindowFeatures.__new__(WindowFeatures)
        encoder.windows = {}
        encoder.partial_enabled = True
        encoder.reset()

        def rounded(data):
            """Simulate a provider whose crop chooses a different convolution algorithm."""
            result = self.simple_prefix(data)
            if data.shape != INPUT:
                result += .001
            return result

        encoder._run = rounded
        encoder.encode(self.input)
        for i, mode in enumerate(("window_probe", "full"), start=1):
            self.input[:, :, 91:325, :] = i
            actual = encoder.encode(self.input)
            self.assertEqual(encoder.last_mode, mode)
            np.testing.assert_array_equal(actual, self.simple_prefix(self.input))
        self.assertEqual(list(encoder.windows.values()), [False])
