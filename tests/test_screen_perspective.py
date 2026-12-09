"""Test four-sided display evidence and remapping onto the original frame."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("cv2") and find_spec("numpy"), "optional Studio vision runtime")
class ScreenPerspectiveTests(unittest.TestCase):
    def test_tilted_bezel_and_source_projection(self):
        """Measure four sides and project the full rectified rectangle to the same frame."""
        import cv2
        import numpy as np

        from voice_studio.vision.screen_perspective import find_display_quad, rectify_display
        from voice_studio.vision.screen_perspective_ocr import picture_box

        frame = np.full((420, 600, 3), 65, np.uint8)
        corners = np.array([[120, 80], [453, 135], [421, 322], [99, 263]], np.int32)
        cv2.fillConvexPoly(frame, corners, (140, 112, 72))
        cv2.polylines(frame, [corners], True, (232, 235, 238), 4)
        measured = find_display_quad(frame, (.15, .15, .64, .67), "tv")
        self.assertIsNotNone(measured)
        np.testing.assert_allclose(measured, corners, atol=4)
        rectified, inverse = rectify_display(frame, measured)
        height, width = rectified.shape[:2]
        box = picture_box((0, 0, 1, 1), inverse, (600, 420), (0, 0, width, height))
        np.testing.assert_allclose(box, (99 / 600, 80 / 420, 354 / 600, 242 / 420), atol=.02)

    def test_unconfirmed_and_frontal_displays_skip_retry(self):
        """A detector box alone or a frontal bezel does not trigger another OCR pass."""
        import cv2
        import numpy as np

        from voice_studio.vision.screen_perspective import find_display_quad

        frame = np.full((420, 600, 3), 65, np.uint8)
        box = (.15, .15, .64, .67)
        cv2.line(frame, (120, 80), (453, 135), (232, 235, 238), 4)
        cv2.line(frame, (120, 80), (99, 263), (232, 235, 238), 4)
        cv2.line(frame, (99, 263), (421, 322), (232, 235, 238), 4)
        self.assertIsNone(find_display_quad(frame, box, "tv"))
        frame.fill(65)
        cv2.rectangle(frame, (120, 90), (430, 285), (232, 235, 238), 4)
        self.assertIsNone(find_display_quad(frame, box, "tv"))

    def test_screen_retry_retains_ordinary_readings(self):
        """Preserve original text and add an independently positioned screen line."""
        from unittest.mock import patch

        import numpy as np

        from voice_studio.vision.scene_ocr import FULL
        from voice_studio.vision.screen_perspective_ocr import add_display_readings

        jobs = [((320, "screen.png", FULL, 600, 420), (np.eye(3), (600, 420), (0, 0, 600, 420)))]
        original = {"text": "Existing", "box": [.1, .1, .4, .1]}
        recognized = {0: [{"text": "Another reading", "box": [.11, .1, .39, .1]},
                          {"text": "Screen title", "box": [.12, .5, .25, .1]}]}
        readings = {320: [original]}
        with patch("voice_studio.vision.screen_perspective_ocr.recognize", return_value=(recognized, {})):
            added, _ = add_display_readings(jobs, readings, page_mode=11)
        self.assertEqual(added, 1)
        self.assertEqual(readings[320], [original, {"text": "Screen title", "box": [.12, .5, .25, .1],
                                                   "recognitionInput": "screen-perspective"}])
