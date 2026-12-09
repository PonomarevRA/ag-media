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
