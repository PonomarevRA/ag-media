"""Regression guards for measurement and adaptive pre-inference copies."""

from importlib.util import find_spec
from unittest import TestCase, skipUnless


@skipUnless(find_spec("cv2") and find_spec("numpy"), "optional Studio vision runtime")
class RecognitionPhotometryTests(TestCase):
    def setUp(self):
        """Load vision dependencies only in the production vision environment."""
        import numpy as np

        from voice_studio.vision.recognition_photometry import measure_recognition_input, prepare_recognition_input

        self.np = np
        self.measure = measure_recognition_input
        self.prepare = prepare_recognition_input

    def test_already_readable_and_featureless_views_keep_original_pixels(self):
        """Avoid a second variant when useful source contrast is already present or impossible."""
        gradient = self.np.tile(self.np.linspace(40, 220, 144, dtype="uint8"), (96, 1))
        readable = self.np.repeat(gradient[:, :, None], 3, axis=2)
        blank = self.np.full((96, 144), 19, dtype="uint8")
        noise = self.np.random.default_rng(517).normal(19, 3, blank.shape)
        dark_noise = noise.clip(0, 255).astype("uint8")
        for source in (readable, blank, dark_noise):
            for purpose in ("ocr", "detector"):
                with self.subTest(purpose=purpose, shape=source.shape):
                    adjusted, report = self.prepare(source, purpose=purpose)
                    self.assertFalse(report["applied"])
                    self.assertIs(adjusted, source)

    def test_dark_detail_is_lifted_without_mutating_source_pixels_or_geometry(self):
        """OCR enhancement preserves the coordinate grid and the independently retained source."""
        y, x = self.np.indices((96, 144))
        source = (17 + 14 * ((x // 13 + y // 11) % 2) + (x // 18)).astype("uint8")
        original = source.copy()
        adjusted, report = self.prepare(source, purpose="ocr")
        self.assertTrue(report["applied"])
        self.assertGreater(self.np.median(adjusted), self.np.median(source))
        self.assertEqual(adjusted.shape, source.shape)
        self.assertEqual(adjusted.dtype, source.dtype)
        self.np.testing.assert_array_equal(source, original)

    def test_estimates_shadow_and_color_separately(self):
        """A dark patch raises shadow occupancy and color is visible only in the colored image."""
        dark = self.np.full((96, 144, 3), 34, dtype="uint8")
        bright = self.np.full_like(dark, 149)
        colorful = self.np.full_like(bright, (66, 133, 174))
        self.assertLess(self.measure(dark)["lumaP50"], self.measure(bright)["lumaP50"])
        self.assertGreater(self.measure(dark)["shadowFraction"], self.measure(bright)["shadowFraction"])
        self.assertGreater(self.measure(colorful)["saturation"], self.measure(bright)["saturation"])
