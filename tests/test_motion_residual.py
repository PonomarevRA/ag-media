"""Protect exposure-normalized residuals on small deterministic frame pairs."""

from unittest import TestCase, skipIf

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None


@skipIf(cv2 is None, "OpenCV motion analysis runs in the visual worker")
class MotionResidualTests(TestCase):
    def setUp(self):
        """Build a lightly textured aligned image with measurable brightness range."""
        from voice_studio.vision.motion_residual import measure_residual

        self.measure = measure_residual
        y, x = np.indices((100, 160))
        value = np.asarray(35 + (x + y) % 167, dtype=np.uint8)
        self.reference = np.repeat(value[:, :, None], 3, axis=2)

    def test_affine_exposure_does_not_hide_local_change(self):
        """Remove the global exposure shift while keeping a planted object."""
        current = cv2.addWeighted(self.reference, 1.27, self.reference, 0, 15)
        current[32:50, 40:66] = 10
        result = self.measure(self.reference, current)
        self.assertEqual(result.status, "measured")
        self.assertAlmostEqual(result.gain, 1.27, delta=.06)
        self.assertAlmostEqual(result.bias, 15, delta=6)
        expected = np.zeros(current.shape[:2], dtype=np.uint8)
        expected[32:50, 40:66] = 255
        np.testing.assert_array_equal(result.mask, expected)

    def test_color_change_at_equal_luminance(self):
        """Retain a change in hue when the grayscale raster is identical."""
        previous = np.full((100, 160, 3), 105, dtype=np.uint8)
        current = previous.copy()
        current[32:43, 51:70] = (23, 149, 50)
        np.testing.assert_array_equal(cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY),
                                      cv2.cvtColor(current, cv2.COLOR_BGR2GRAY))
        measured = self.measure(previous, current)
        self.assertEqual(np.count_nonzero(measured.mask), 11 * 19)

    def test_invalid_border_and_isolated_noise(self):
        """Exclude warp holes and uncorroborated pixels without changing input."""
        current = self.reference.copy()
        current[:, :15] = 0
        current[55, 55] = 0
        current[35:37, 85:87] = 220
        valid = np.ones(current.shape[:2], dtype=bool)
        valid[:, :15] = False
        original = current.copy()
        result = self.measure(self.reference, current, valid)
        self.assertAlmostEqual(result.valid_fraction, .90625)
        self.assertAlmostEqual(result.changed_fraction, 4 / np.count_nonzero(valid))
        self.assertFalse(result.mask[:, :15].any())
        self.assertEqual(result.mask.dtype, np.uint8)
        np.testing.assert_array_equal(current, original)

    def test_lack_of_coverage_reports_unreliable(self):
        """Keep unavailable measurements distinct from quiet valid frames."""
        valid = np.zeros(self.reference.shape[:2], dtype=np.uint8)
        result = self.measure(self.reference, self.reference, valid)
        self.assertEqual(result.status, "unreliable")
        self.assertFalse(result.mask.any())
        identical = self.measure(self.reference, self.reference)
        self.assertEqual(identical.status, "measured")
        self.assertEqual(identical.changed_fraction, 0.)

    def test_pass_scratch_can_be_reused_after_an_unreliable_pair(self):
        """A borrowed mask can be overwritten and valid pairs start clean each time."""
        from voice_studio.vision.motion_residual import ResidualScratch

        shape = self.reference.shape[:2]
        scratch = ResidualScratch(shape)
        current = self.reference.copy()
        current[32:43, 51:70] = (2, 245, 201)
        expected = self.measure(self.reference, current)
        measured = self.measure(self.reference, current, scratch=scratch)
        np.testing.assert_array_equal(measured.mask, expected.mask)
        unavailable = self.measure(self.reference, self.reference, np.zeros(shape, bool), scratch=scratch)
        self.assertIs(unavailable.mask, measured.mask)
        self.assertFalse(unavailable.mask.any())
        recovered = self.measure(self.reference, current, scratch=scratch)
        np.testing.assert_array_equal(recovered.mask, expected.mask)

    def test_invalid_shape_is_rejected(self):
        """Require two three-channel rasters of identical dimensions."""
        with self.assertRaises(ValueError):
            self.measure(self.reference, self.reference[:, :-1])
