"""One-hop optical-flow decisions with known motion and controlled failure cases."""
import unittest
from unittest.mock import patch

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
else:
    from voice_studio.vision import flow_transfer as flow


@unittest.skipIf(cv2 is None, "Requires OpenCV")
class FlowTransfer(unittest.TestCase):
    """Predictions are all-or-none, and must never alias a detection on the source frame."""

    def setUp(self):
        """Create a textured object with a known four-pixel motion and plain background."""
        self.a = np.zeros((256, 320, 3), np.uint8)
        self.b = np.zeros_like(self.a)
        self.texture = np.random.default_rng(2).integers(20, 220, (128, 160, 3), np.uint8)
        self.a[64:192, 80:240] = self.texture
        self.b[62:190, 84:244] = self.texture
        self.item = dict(label="book", score=.8, box=[.25, .25, .5, .5], details={"tags": []})

    def test_motion(self):
        """Preserve dimensions and metadata and estimate subpixel displacement on both axes."""
        self.a.setflags(write=False)
        self.b.setflags(write=False)
        moved = flow.transfer(self.a, self.b, [self.item])
        self.assertIsNotNone(moved)
        self.assertEqual(moved[0]["label"], "book")
        self.assertEqual(moved[0]["score"], .8)
        np.testing.assert_allclose(moved[0]["box"], [.25 + 4/320, .25 - 2/256, .5, .5], atol=.0005)
        moved[0]["details"]["tags"].append("changed")
        self.assertEqual(self.item["details"]["tags"], [])
        self.assertEqual(self.item["box"], [.25, .25, .5, .5])

    def test_occlusion_and_new_object(self):
        """A corner majority cannot overrule a fresh caption or a local occlusion."""
        for y, x in [(80, 105), (14, 24)]:
            edited = self.b.copy()
            edited[y:y+18, x:x+20] = (255, 0, 0)
            self.assertIsNone(flow.transfer(self.a, edited, [self.item]))

    def test_invalid_and_weak(self):
        """Weak, clipped and invalid detections must force full inference for the whole frame."""
        for change in [dict(score=.49), dict(score=float("nan")), dict(trackingProposalOnly=True),
                       dict(box=[.25, 0, .5, .5]), dict(box=[.25, .25, .5]), dict(box=None),
                       dict(box=[.25, .25, .02, .02]), dict(box=[.25, .25, .9, .1])]:
            with self.subTest(change=change):
                self.assertIsNone(flow.transfer(self.a, self.b, [self.item, {**self.item, **change}]))
        self.assertIsNone(flow.transfer(self.a, self.b, []))

    def test_cut_and_missing_texture(self):
        """Reject cuts, untextured views and incompatible image buffers."""
        blank = np.zeros_like(self.a)
        self.assertIsNone(flow.transfer(blank, blank, [self.item]))
        for target in (255 - self.b, self.b[4:], self.b[:, :, 1], self.b.astype(np.float32), None):
            self.assertIsNone(flow.transfer(self.a, target, [self.item]))

    def test_backward_and_exception(self):
        """Check reciprocal motion independently from the high-level appearance check."""
        original = cv2.calcOpticalFlowPyrLK
        calls = []

        def stale_reverse(*args, **kwargs):
            """Simulate a good one-way match whose reverse lands five pixels away."""
            result, status, errors = original(*args, **kwargs)
            calls.append(True)
            if len(calls) == 2:
                result += 5
            return result, status, errors

        with patch.object(cv2, "calcOpticalFlowPyrLK", side_effect=stale_reverse):
            self.assertIsNone(flow.transfer(self.a, self.b, [self.item]))
            self.assertEqual(len(calls), 2)
        with patch.object(cv2, "calcOpticalFlowPyrLK", side_effect=cv2.error("failed")):
            self.assertIsNone(flow.transfer(self.a, self.b, [self.item]))

    def test_two_objects(self):
        """Batch both directions once, retaining object order and independent motion."""
        first = np.zeros_like(self.a)
        second = np.zeros_like(first)
        first[64:192, 40:120] = self.texture[:, :80]
        first[64:192, 200:280] = self.texture[:, 80:]
        second[64:192, 42:122] = self.texture[:, :80]
        second[64:192, 197:277] = self.texture[:, 80:]
        anchors = [dict(self.item, box=[.125, .25, .25, .5]),
                   dict(self.item, label="table", box=[.625, .25, .25, .5])]
        with patch.object(cv2, "calcOpticalFlowPyrLK", wraps=cv2.calcOpticalFlowPyrLK) as calls:
            result = flow.transfer(first, second, anchors)
            self.assertEqual(calls.call_count, 2)
        self.assertIsNotNone(result)
        self.assertEqual([item["label"] for item in result], ["book", "table"])
        np.testing.assert_allclose([item["box"][0] for item in result], [42/320, 197/320], atol=.0005)

    def test_bounds(self):
        """Refuse partial targets instead of clipping a box at the right edge."""
        source = np.zeros_like(self.a)
        target = np.zeros_like(self.a)
        source[64:192, 158:318] = self.texture
        target[64:192, 162:] = self.texture[:, :158]
        near_edge = dict(self.item, box=[158/320, .25, .5, .5])
        self.assertIsNone(flow.transfer(source, target, [near_edge]))
