"""Prove that Metal NMS preserves the order and retry boundaries used by Studio."""
import os
import sys
from unittest import TestCase, skipUnless
from unittest.mock import patch

try:
    import cv2
    import numpy as np
except ImportError:
    np = None
else:
    from voice_studio.vision.nano_nms import KEEP, suppress
    from voice_studio.vision.nano_outputs import ANCHORS, CAPACITY, FIELDS, GPUOutputs, _unpack
    from voice_studio.vision.nano_remote import ResidentGPU


@skipUnless(np is not None, "Requires vision runtime")
class SelectionTests(TestCase):
    """Check the optional selection flag without any GPU dependency."""

    def test_rank_order_and_count(self):
        """Use NMS rank instead of anchor order and reject oversized compact results."""
        rows = np.zeros((2, KEEP+1, FIELDS), np.float32)
        rows[:, 0, 0].view(np.uint32)[:] = [2, KEEP+1]
        rows[0, 1] = [44, 20, 20, 30, 30, .9, 3]
        rows[0, 2] = [2, 50, 50, 30, 30, .6, 2]
        first, overflow = _unpack(rows, selected=True)
        self.assertEqual(first[2:], ([3, 2], False, True))
        self.assertEqual(overflow, ([], [], [], True))

    def test_client_projection(self):
        """Skip CPU NMS only for explicit verified rows, preserving clipping and labels."""
        lane = ResidentGPU.__new__(ResidentGPU)
        entry = (4, np.zeros((416, 416, 3), np.uint8), .2)
        values = ([[104., 104., 208., 208.]], [.75], [2], False)
        expected = lane._decode((entry, values))
        self.assertEqual(len(expected[1][2]), 1)
        with patch.object(cv2.dnn, "NMSBoxesBatched", side_effect=AssertionError):
            actual = lane._decode((entry, (*values, True)))
        self.assertEqual(actual[1][2], expected[1][2])
        for flags in [(False,), (1,), (True, True)]:
            with self.assertRaises(ValueError):
                lane._decode((entry, (*values, *flags)))


@skipUnless(np is not None and sys.platform == "darwin" and os.getenv("AG_MEDIA_NANOGPU_REAL") == "1",
            "Requires Apple Metal and torch.mps")
class MetalSelectionTests(TestCase):
    """Compare device-side selection with the OpenCV implementation used at runtime."""

    @staticmethod
    def select(rows):
        """Run the same shader and compact readback used after device proposal decoding."""
        import torch
        raw = suppress(torch.as_tensor(rows, device="mps")).cpu().numpy()
        return _unpack(raw, selected=True)

    def test_greedy_ties_classes_and_guard(self):
        """Test tied anchors, an overlap chain, cross-class offsets and unsafe rows."""
        rows = np.zeros((6, CAPACITY+1, FIELDS), np.float32)
        rows[:, 0, 0].view(np.uint32)[:] = [4, 2, CAPACITY+1, 1, 0, 2]
        rows[0, 1:5] = [[90, 3, 0, 10, 10, .75, 1], [5, 0, 0, 10, 10, .75, 1],
                        [10, 6, 0, 10, 10, .75, 1], [42, 6, 0, 10, 10, .75, 2]]
        rows[1, 1:3] = [[5, 0, 0, 29, 5, .9, 1], [10, 11, 0, 29, 5, .8, 1]]
        rows[3, 1] = [5, 0, np.nan, 10, 10, .75, 2]
        rows[5, 1:3] = [[11, -10, -10, 10, 10, .8, 1], [12, -10, -10, 10, 10, .7, 2]]
        results = self.select(rows)
        self.assertEqual(results[0][2:], ([1, 1, 2], False, True))
        self.assertEqual([box[0] for box in results[0][0]], [0, 6, 6])
        self.assertEqual(results[1:4], [([], [], [], True)] * 3)
        self.assertEqual(results[4], ([], [], [], False, True))
        self.assertEqual(results[5][2], [1])

    def test_full_capacity(self):
        """Compare all 256 candidate slots, shuffled atomic order and a multi-image batch."""
        rows = np.zeros((8, CAPACITY+1, FIELDS), np.float32)
        rng = np.random.default_rng(113)
        rows[:, 0, 0].view(np.uint32)[:] = CAPACITY
        for image in rows:
            image[1:, 0] = rng.permutation(CAPACITY)
            image[1:, 1:3] = rng.uniform(-100, 250, (CAPACITY, 2))
            image[1:, 3:5] = rng.uniform(20, 190, (CAPACITY, 2))
            image[1:, 5] = rng.integers(2, 10, CAPACITY) / 10
            image[1:, 6] = rng.integers(1, 5, CAPACITY)
        for candidates, actual in zip(_unpack(rows), self.select(rows), strict=True):
            boxes, scores, classes, _ = candidates
            ids = cv2.dnn.NMSBoxesBatched(boxes, scores, classes, .1, .45)[:KEEP]
            expected = [[items[i] for i in ids] for items in (boxes, scores, classes)]
            self.assertEqual(actual, (*expected, False, True))

    def test_decode_and_provider_failure(self):
        """Exercise proposal emission through NMS and preserve raw rows after kernel failure."""
        import torch
        data = np.zeros((1, ANCHORS, 112), np.float32)
        data[0, :2, 3] = [.7, .9]
        packed = torch.as_tensor(data, device="mps")
        with patch.dict(os.environ, AG_MEDIA_GPU_NMS="1"):
            decoder = GPUOutputs()
        result = decoder.decode(packed, [.2])[0]
        self.assertEqual(decoder.backend, "metal-nms")
        self.assertEqual(result[2:], ([3], False, True))
        with patch("voice_studio.vision.nano_nms.suppress", side_effect=RuntimeError):
            original = decoder.decode(packed, [.2])[0]
        self.assertEqual(original[2:], ([3, 3], False))
        self.assertEqual(decoder.backend, "metal")
        self.assertFalse(decoder.nms)
