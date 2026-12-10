"""Check that image registration fits shared structure and rejects local-only movement."""

from unittest import TestCase, skipIf

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None


@skipIf(cv2 is None, "OpenCV registration runs in the visual worker environment")
class MotionRegistrationTests(TestCase):
    def setUp(self):
        """Use reproducible features at multiple scales."""
        from voice_studio.vision.motion_registration import register_frames

        self.register = register_frames
        self.frame = self.texture(10)

    def texture(self, seed):
        """Build a distinct grayscale scene with physical corner structure."""
        raw = np.random.default_rng(seed).integers(20, 230, (180, 320), dtype=np.uint8)
        image = cv2.GaussianBlur(raw, (5, 5), 1.0)
        cv2.rectangle(image, (24, 18), (84, 67), 189, 2)
        cv2.rectangle(image, (207, 82), (238, 146), 55, 3)
        return image

    def warp(self, image, dx, dy, roll=0, scale=1.0):
        """Compute and apply an exact source-to-target transform for comparison."""
        matrix = cv2.getRotationMatrix2D((160, 90), roll, scale).astype(np.float32)
        matrix[:, 2] += dx, dy
        result = cv2.warpAffine(image, matrix, (320, 180), borderMode=cv2.BORDER_REFLECT_101)
        return result, matrix

    def check_registration(self, result, expected):
        """Check alignment error at separated positions rather than at the frame center alone."""
        self.assertEqual(result.status, "aligned")
        self.assertEqual(result.matrix.shape, (2, 3))
        self.assertEqual(result.matrix.dtype, np.float32)
        self.assertGreaterEqual(result.confidence, 0.)
        self.assertLessEqual(result.confidence, 1.)
        self.assertIn(result.support, range(5, 13))
        positions = np.float32([[24, 20, 1], [270, 150, 1], [266, 40, 1]])
        error = np.linalg.norm(positions @ (result.matrix - expected).T, axis=1)
        self.assertLess(float(error.max()), 1.5)

    def test_translation_is_previous_to_current(self):
        """Recover shift and produce a downstream-ready float32 affine."""
        target, expected = self.warp(self.frame, 21, -8)
        self.check_registration(self.register(self.frame, target), expected)

    def test_zoom_and_rotation_with_motion_outlier(self):
        """Fit a similarity despite an independently replaced central area."""
        target, expected = self.warp(self.frame, 6, 3, 2.5, 1.045)
        target[62:115, 95:191] = self.texture(12)[62:115, 95:191]
        self.check_registration(self.register(self.frame, target), expected)

    def test_different_scenes_abstain(self):
        """A hard cut cannot be interpreted as apparent motion."""
        result = self.register(self.frame, self.texture(71))
        self.assertEqual(result.status, "unreliable")
        self.assertIsNone(result.matrix)

    def test_foreground_only_shift_abstains(self):
        """A distinct moving object on a flat field cannot establish background motion."""
        image = np.full(self.frame.shape, 134, dtype=np.uint8)
        image[66:117, 108:169] = self.frame[66:117, 108:169]
        target, _ = self.warp(image, 15, 3)
        result = self.register(image, target)
        self.assertEqual(result.status, "unreliable")
        self.assertIsNone(result.matrix)

    def test_uninformative_frames_abstain(self):
        """Small and textureless frames produce explicit unavailable evidence."""
        for shape in ((12, 30), (180, 320)):
            with self.subTest(shape=shape):
                empty = np.full(shape, 74, dtype=np.uint8)
                result = self.register(empty, empty)
                self.assertEqual(result.status, "unreliable")
                self.assertIsNone(result.matrix)

    def test_invalid_frame_contract(self):
        """Reject different shapes, unintended color channels, and float input."""
        for invalid in (self.frame[:, :-8], self.frame[..., None], self.frame.astype(np.float32)):
            with self.subTest(shape=invalid.shape, dtype=invalid.dtype):
                with self.assertRaises(ValueError):
                    self.register(self.frame, invalid)
