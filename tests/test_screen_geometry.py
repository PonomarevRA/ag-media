"""Validate locally corroborated interface rhythm with split-screen fixtures."""

from importlib.util import find_spec
from unittest import TestCase, skipUnless


@skipUnless(find_spec("cv2") and find_spec("numpy"), "optional Studio vision runtime")
class ScreenGeometryTests(TestCase):
    def setUp(self):
        """Build a fixed-size high-contrast seam beside a neutral simulated screen."""
        import cv2
        import numpy as np

        from voice_studio.vision.screen_geometry import interface_blocks

        self.cv2 = cv2
        self.np = np
        self.interface_blocks = interface_blocks
        self.width, self.height = 960, 540
        self.frame = np.full((self.height, self.width, 3), 72, np.uint8)
        self.frame[:, 624:] = 218

    def test_original_ocr_takes_priority_across_crop_groups(self):
        """Avoid replacing a primary screenshot line with a conflicting corrected crop."""
        from voice_studio.vision.screen_analysis import merge_readings

        raw = {"text": "Original", "box": [.1, .1, .2, .1]}
        corrected = {"text": "Incorrect", "box": [.12, .1, .12, .1],
                     "recognitionInput": "adaptive"}
        recovered = {**corrected, "text": "Missing title", "box": [.5, .1, .2, .1]}
        self.assertEqual(merge_readings([corrected, recovered], [raw]), [raw, recovered])

    def test_joint_rows_recover_visible_tiles_but_leave_holes_empty(self):
        """Require a measured contour for every reported cell, including recovered grid members."""
        drawn = set()
        x_positions, y_positions = (653, 723, 793, 863), (80, 145, 210)
        for row, y in enumerate(y_positions):
            for col, x in enumerate(x_positions):
                if (row, col) in {(0, 1), (0, 2), (1, 3)}:
                    continue
                self.cv2.rectangle(self.frame, (x, y), (x + 36, y + 36), (140, 140, 140), -1)
                drawn.add((x, y))
        results = self.interface_blocks(self.frame)
        cells = [item for item in results if item["kind"] == "grid-cell"]
        measured = {(round(item["box"][0] * self.width), round(item["box"][1] * self.height)) for item in cells}
        self.assertEqual(measured, drawn)
        repaired = [item for item in cells if item["basis"] == "visible-shape-on-repeated-grid"]
        self.assertEqual(len(repaired), 2)
        self.assertTrue(all(item["rhythm"] == {"axis": "vertical", "stepPx": 65.0, "support": 3}
                            for item in repaired))

    def test_panel_motif_can_corroborate_a_column_without_row_evidence(self):
        """Prove the scoped fallback and supplied whole-frame points give the same three tiles."""
        for y in (45, 455):
            self.cv2.rectangle(self.frame, (654, y), (915, y + 35), (69, 69, 69), 2)
        for y in (126, 210, 294):
            self.cv2.rectangle(self.frame, (748, y), (791, y + 43), (178, 178, 178), -1)
            self.cv2.circle(self.frame, (770, y + 21), 8, (210, 72, 50), -1)
            self.cv2.line(self.frame, (764, y + 16), (776, y + 25), (33, 204, 234), 2)

        scoped = self.interface_blocks(self.frame)
        points = [{"x": 770 / self.width, "y": (y + 21) / self.height} for y in (126, 210, 294)]
        supplied = self.interface_blocks(self.frame, frame_rhythms=[{"points": points, "confidence": .98}])
        self.assertEqual(scoped, supplied)
        unmatched = [{"x": 900 / self.width, "y": (y + 21) / self.height} for y in (126, 210, 294)]
        self.assertEqual(scoped, self.interface_blocks(self.frame, frame_rhythms=[{"points": unmatched, "confidence": .98}]))
        cells = [item for item in scoped if item["basis"] == "outline-and-panel-rhythm"]
        self.assertEqual(len(cells), 3)
        self.assertEqual(cells[0]["rhythm"], {"axis": "vertical", "stepPx": 84.0, "support": 3})

    def test_seam_and_unmatched_global_motif_are_insufficient(self):
        """A suggested rhythm outside the screen cannot create any interface boxes."""
        points = [{"x": x / self.width, "y": .5} for x in (100, 200, 300)]
        self.assertEqual(self.interface_blocks(self.frame, frame_rhythms=[{"points": points, "confidence": .99}]), [])

    def test_intervening_headline_fragments_disqualify_apparent_cells(self):
        """A geometrically regular subset of glyphs is rejected when their gaps carry text edges."""
        from voice_studio.vision.screen_geometry_rhythm import isolated_row

        row = [(10, 15, 25, 25), (85, 15, 25, 25), (160, 15, 25, 25)]
        edges = self.np.zeros((70, 200), dtype=self.np.uint8)
        self.assertTrue(isolated_row(row, edges))
        edges[22:31:4, 40:78] = 255
        self.assertFalse(isolated_row(row, edges))
