"""Qualify surface registration, compositing and the refinement masks."""

from importlib.util import find_spec
from unittest import TestCase, skipUnless


@skipUnless(find_spec("cv2") and find_spec("numpy"), "optional Studio vision runtime")
class BackgroundRepairTests(TestCase):
    def setUp(self):
        """Create distinct textured landmarks and an occluder on a planar surface."""
        import cv2
        import numpy as np

        self.cv2 = cv2
        self.np = np
        rng = np.random.default_rng(73)
        clean = np.full((300, 400, 3), 90, np.uint8)
        for x, y, radius in rng.integers([12, 12, 3], [388, 288, 15], (180, 3)):
            color = tuple(map(int, rng.integers(30, 235, 3)))
            cv2.circle(clean, (int(x), int(y)), int(radius), color, 2)
        self.clean = clean
        self.target = clean.copy()
        self.hole = np.zeros(clean.shape[:2], bool)
        self.hole[120:180, 165:230] = True
        self.target[self.hole] = [0, 0, 230]
        transform = np.float32([[1, .007, 7], [.01, 1, -5]])
        self.donor = cv2.warpAffine(clean, transform, (400, 300))
        self.polygon = [[.06, .06], [.94, .06], [.94, .94], [.06, .94]]

    def test_verified_cross_cut_surface_recovers_hidden_pixels(self):
        """Transfer from matching landmarks while preserving every untouched source pixel."""
        from voice_studio.vision.background_repair import repair_background

        spec = {"surface_id": "wall", "label": "Wall", "target_polygon": self.polygon,
                "source_polygon": self.polygon}
        surface = (13, self.donor, self.np.zeros_like(self.hole), spec, {"actualMs": 6000})
        plate, hole, refine, _, provenance, _, evidence = repair_background(
            self.target, self.hole, [], 0, True, [surface])
        self.assertEqual(evidence[0]["status"], "matched")
        self.assertGreater(evidence[0]["transferredPixels"], .9 * hole.sum())
        self.assertTrue(self.np.array_equal(plate[~hole], self.target[~hole]))
        self.assertTrue(self.np.all(provenance[hole & ~refine] == 13))

    def test_verified_plane_can_replace_agreeing_but_wrong_temporal_donors(self):
        """Prefer a locally qualified source when distant motion aligns the rest of the frame."""
        from voice_studio.vision.background_repair import repair_background

        wrong = self.clean.copy()
        wrong[self.hole] = [130, 40, 40]
        visible = self.np.zeros_like(self.hole)
        spec = {"surface_id": "wall", "label": "Wall", "target_polygon": self.polygon,
                "source_polygon": self.polygon}
        surface = (13, self.donor, visible, spec, {})
        donors = [(1, wrong, visible), (2, wrong, visible)]
        baseline = repair_background(self.target, self.hole, donors, 0, True)
        revised = repair_background(self.target, self.hole, donors, 0, True, [surface])
        self.assertGreater(revised[-1][0]["replacedTemporalPixels"], .8 * self.hole.sum())
        error = lambda plate: self.np.abs(plate[self.hole].astype(float) - self.clean[self.hole]).mean()
        self.assertLess(error(revised[0]), error(baseline[0]))
        self.assertTrue(self.np.array_equal(revised[0][~self.hole], self.target[~self.hole]))

    def test_reject_unrelated_wall_and_keep_repair_mask(self):
        """Treat matching labels as reference metadata when the image has no shared anchors."""
        from voice_studio.vision.background_repair import repair_background

        spec = {"surface_id": "wall", "label": "Wall", "target_polygon": self.polygon,
                "source_polygon": self.polygon}
        surface = (13, self.np.full_like(self.donor, 80), self.np.zeros_like(self.hole), spec, {})
        _, hole, refine, _, provenance, _, evidence = repair_background(
            self.target, self.hole, [], 2, True, [surface])
        self.assertEqual(evidence[0]["transferredPixels"], 0)
        self.assertFalse(provenance.any())
        self.assertTrue(self.np.array_equal(hole, refine))
