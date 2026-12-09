"""Check equivalent percentiles and scratch lifetime across sampled video frames."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("cv2") and find_spec("numpy"), "optional Studio vision runtime")
class FrameContrastTests(unittest.TestCase):
    def test_rgb_subcells_separate_colors_with_identical_luminance(self):
        """Color can mark the boundary between regions with the same luminance."""
        import cv2
        import numpy as np

        from voice_studio.vision.frame_contrast import ContrastScratch, measure_contrast_grid

        frame = np.full((128, 128, 3), (0, 0, 120), np.uint8)
        frame[:32, 16:32] = (0, 61, 0)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.assertEqual(np.unique(gray).tolist(), [36])
        scratch = ContrastScratch()
        grid = measure_contrast_grid(gray, [0, 0, 1, 1], bgr=frame, scratch=scratch)
        self.assertEqual([index for index, cell in enumerate(grid["cells"]) if "children" in cell], [0])
        cell = grid["cells"][0]
        self.assertEqual(cell["rgb"], [60, 30.5, 0])
        self.assertEqual(cell["rgbSpread"], [120, 61, 0])
        self.assertEqual([child["rgb"] for child in cell["children"]],
                         [[120, 0, 0], [0, 61, 0], [120, 0, 0], [0, 61, 0]])
        measure_contrast_grid(gray, [0, 0, 1, 1], bgr=np.zeros_like(frame), scratch=scratch)
        self.assertEqual(cell["children"][0]["rgb"], [120, 0, 0])

    def test_fine_rgb_cells_follow_coherent_color_edges_under_the_frame_budget(self):
        """Refine equal-luminance edges in both directions, including an off-center edge."""
        import cv2
        import numpy as np

        from voice_studio.vision.frame_contrast import ContrastScratch, measure_contrast_grid

        scratch = ContrastScratch()
        for axis, edge_offset, expected in ((0, 8, "horizontal"), (1, 12, "vertical")):
            with self.subTest(axis=expected):
                frame = np.full((128, 128, 3), (0, 0, 120), np.uint8)
                frame.swapaxes(0, axis)[edge_offset:] = (0, 61, 0)
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                grid = measure_contrast_grid(gray, [0, 0, 1, 1], bgr=frame, scratch=scratch)
                refined = [child for parent in grid["cells"] for child in parent.get("children", [])
                           if "colorBoundary" in child]
                self.assertEqual(len(refined), 4)
                self.assertEqual(refined[0], grid["cells"][0]["children"][0])
                for child in refined:
                    boundary = child["colorBoundary"]
                    self.assertEqual(boundary["axis"], expected)
                    self.assertEqual(boundary["lumaDelta"], 0)
                    self.assertGreater(boundary["chromaDelta"], 12)
                    self.assertEqual(len(child["children"]), 4)
                    self.assertEqual(child["children"][0]["rgb"], [120, 0, 0])
                    self.assertNotEqual(child["children"][3]["rgb"], child["children"][0]["rgb"])

    def test_brightness_edges_and_smooth_or_isolated_color_do_not_get_fine_cells(self):
        """Keep fine sampling off for bright edges, gradual color drift and tiny spots."""
        import cv2
        import numpy as np

        from voice_studio.vision.frame_contrast import ContrastScratch, measure_contrast_grid

        scratch = ContrastScratch()
        bright_edge = np.full((128, 128, 3), (0, 0, 120), np.uint8)
        bright_edge[:, 8:] = (0, 220, 0)
        ramp = np.zeros_like(bright_edge)
        ramp[:, :, 2] = np.linspace(255, 0, 128).round().astype(np.uint8)
        ramp[:, :, 1] = np.linspace(0, 130, 128).round().astype(np.uint8)
        spot = np.full_like(bright_edge, (0, 0, 120))
        spot[:4, 8:12] = (0, 61, 0)
        for name, frame in (("bright edge", bright_edge), ("ramp", ramp), ("spot", spot)):
            with self.subTest(case=name):
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                grid = measure_contrast_grid(gray, [0, 0, 1, 1], bgr=frame, scratch=scratch)
                self.assertFalse(any("children" in child for parent in grid["cells"]
                                     for child in parent.get("children", [])))

    def test_worker_scratch_keeps_exact_percentiles_and_previous_results(self):
        """Preallocated buffers stay in place and do not alias any returned grid."""
        import cv2
        import numpy as np

        from voice_studio.vision.frame_contrast import ContrastScratch, measure_contrast_grid

        rng = np.random.default_rng(122)
        frame = rng.integers(0, 256, (60, 124), np.uint8)
        original = frame.copy()
        bounds = [.1, .2, .8, .6]
        scratch = ContrastScratch()
        result = measure_contrast_grid(frame, bounds, scratch=scratch)
        smooth = cv2.medianBlur(frame, 3)
        expected = []
        for row in range(0, 60, 15):
            for col in range(0, 124, 31):
                values = np.percentile(smooth[row:row + 15, col:col + 31], (10, 50, 90))
                expected.append(tuple(round(float(value), 1) for value in values))
        actual = [tuple(cell[key] for key in ("lumaP10", "lumaP50", "lumaP90")) for cell in result["cells"]]
        self.assertEqual(actual, expected)
        histogram = scratch.histogram
        pixel_buffers = scratch.buffers
        white = measure_contrast_grid(np.full_like(frame, 255), bounds, scratch=scratch)
        self.assertIs(scratch.histogram, histogram)
        self.assertTrue(all(cell["highlightClip"] == 1.0 for cell in white["cells"]))
        self.assertTrue(all(cell["detail"] == 0.0 for cell in white["cells"]))
        resized_black = measure_contrast_grid(np.zeros((57, 120), np.uint8), bounds, scratch=scratch)
        self.assertTrue(all(cell["shadowClip"] == 1.0 for cell in resized_black["cells"]))
        self.assertIs(scratch.buffers, pixel_buffers)
        measure_contrast_grid(np.zeros((61, 129), np.uint8), bounds, scratch=scratch)
        self.assertIsNot(scratch.buffers, pixel_buffers)
        grown_buffers = scratch.buffers
        self.assertEqual(measure_contrast_grid(frame, bounds, scratch=scratch), result)
        self.assertIs(scratch.buffers, grown_buffers)
        self.assertIs(scratch.histogram, histogram)
        np.testing.assert_array_equal(frame, original)
