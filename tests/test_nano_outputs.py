"""End-to-end checks for the device-side NanoDet proposal decoder."""
import os
from unittest import TestCase, skipUnless

try:
    import numpy as np
except ImportError:
    np = None
else:
    from voice_studio.vision.nano_outputs import ANCHORS, CAPACITY, FIELDS, GPUOutputs, _unpack


@skipUnless(np is not None, "Requires NumPy")
class OutputContractTests(TestCase):
    """Verify the compact transfer format without a GPU runtime."""

    def test_order_and_frame_boundaries(self):
        """Atomic emission order must not affect downstream tie handling or other frames."""
        rows = np.zeros((3, CAPACITY+1, FIELDS), np.float32)
        counters = rows[:, 0, :2].view(np.uint32)
        counters[:] = [[2, 0], [CAPACITY+1, 0], [1, 1]]
        rows[0, 1] = [3380, 5, 6, 7, 8, .75, 12]
        rows[0, 2] = [2703, 1, 2, 3, 4, .75, 13]
        result = _unpack(rows)
        self.assertEqual(result[0], ([[1, 2, 3, 4], [5, 6, 7, 8]], [.75, .75], [13, 12], False))
        self.assertEqual(result[1:], [([], [], [], True)] * 2)

    def test_invalid_results(self):
        """Do not send nonfinite coordinates to OpenCV, even after a finite input."""
        rows = np.zeros((2, CAPACITY+1, FIELDS), np.float32)
        rows[0, 0, :2].view(np.uint32)[0] = 1
        rows[0, 1, 1] = np.nan
        self.assertEqual(_unpack(rows), [([], [], [], True), ([], [], [], False)])


@skipUnless(np is not None and os.getenv("AG_MEDIA_NANOGPU_REAL") == "1", "Requires GPU runtime and weights")
class DeviceOutputTests(TestCase):
    """Check both dispatch paths against the original CPU proposal contract."""

    @classmethod
    def setUpClass(cls):
        """Run on the native device selected by NanoGPU for this host."""
        import sys
        import torch
        cls.torch = torch
        cls.device = "mps" if sys.platform == "darwin" else "cuda"

    def variants(self, data, limits):
        """Check both Metal and portable operators on Apple GPUs, and Torch on CUDA."""
        torch = self.torch
        packet = torch.as_tensor(data, device=self.device)
        decoder = GPUOutputs()
        yield decoder.decode(packet, limits)
        if decoder.backend == "metal":
            params = torch.tensor(limits, device=self.device, dtype=torch.float32)
            yield _unpack(decoder._torch_rows(packet, params).cpu().numpy())

    def test_selection_and_centers(self):
        """Respect class-zero exclusion, ties, varying thresholds and all stride seams."""
        data = np.zeros((2, ANCHORS, 112), np.float32)
        ids = [0, 2703, 2704, 3379, 3380, 3548]
        data[0, ids, 4:6] = .75
        data[0, 1, :2] = .9
        data[1, 0, 7] = .25
        data[0, 0, 80:] = np.tile([-1.e3] * 7 + [1.e3], 4)
        for results in self.variants(data, [.32, .2]):
            self.assertEqual(results[0][1:], ([.75]*6, [4]*6, False))
            self.assertEqual(results[1][1:], ([.25], [7], False))
            self.assertEqual(results[0][0][0], [-52.5, -52.5, 112., 112.])
            self.assertEqual(results[0][0][2], [-48.5, -48.5, 112., 112.])
            self.assertEqual(results[0][0][4], [-96.5, -96.5, 224., 224.])

    def test_retry_guards(self):
        """A single bad frame or a person near the threshold still forces a recheck."""
        data = np.zeros((7, ANCHORS, 112), np.float32)
        data[0, 0, 0] = .320001
        data[1, 1, 1] = .319999
        data[2, 2, 32] = np.nan
        data[3, 3, 111] = np.inf
        data[4, :CAPACITY+1, 5] = .99
        data[5, :CAPACITY, 6] = .99
        for results in self.variants(data, [.32]*7):
            self.assertEqual([r[3] for r in results], [True]*5 + [False, False])
            self.assertEqual(len(results[5][0]), CAPACITY)
            self.assertEqual(results[6][0], [])

    def test_invalid_inputs(self):
        """Reject incorrect layouts and thresholds before GPU commands are issued."""
        x = self.torch.zeros((1, ANCHORS, 112), device=self.device)
        for bad, limits in [(x.cpu(), [.32]), (x.half(), [.32]), (x[:, :-1], [.32]),
                            (x, []), (x, [np.nan]), (x, [1.1])]:
            with self.assertRaises(ValueError):
                GPUOutputs().decode(bad, limits)

    def test_model_and_decode_boxes(self):
        """Compare all selected candidates with the reference decoder on real weights."""
        from voice_paths import model_path
        from voice_studio.vision.nano_gpu import NanoGPU, _unpack as split_heads
        from voice_studio.vision.scene_objects import decode_boxes

        net = NanoGPU(model_path("vision", "nanodet.onnx"))
        x = np.random.default_rng(410).uniform(-1, 1, (4, 3, 416, 416)).astype(np.float32)
        packet = net.packed(x)
        heads = split_heads(packet.cpu().numpy())
        # Choose per-frame gaps between sorted confidences to exercise non-empty results.
        limits = []
        for j in range(len(x)):
            scores = np.concatenate([h[j].max(axis=1) for h in heads[::2]])
            high = np.sort(scores)[-100:]
            k = int(np.diff(high).argmax())
            limits.append(float((high[k]+high[k+1])/2))
        results = GPUOutputs().decode(packet, limits)
        found = 0
        for j, (boxes, scores, classes, retry) in enumerate(results):
            expected = decode_boxes([h[j:j+1] for h in heads], minimum_score=limits[j])
            self.assertFalse(retry)
            self.assertEqual((scores, classes), expected[1:])
            np.testing.assert_allclose(boxes, expected[0], atol=1.e-4, rtol=0)
            found += len(boxes)
        self.assertGreater(found, 0)
