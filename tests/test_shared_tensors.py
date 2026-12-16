"""Require exact NanoDet inputs and bounded storage across scalar and batch calls."""
import unittest

try:
    import cv2
    import numpy as np
except ModuleNotFoundError:
    cv2 = None
else:
    from voice_studio.vision.nano_tensor import NanoTensor
    from voice_studio.vision.scene_objects import DetectorInputScratch, ObjectDetector, SIDE, PIXEL_LUT


@unittest.skipIf(cv2 is None, "Requires the vision runtime")
class TensorReuseTests(unittest.TestCase):
    """Check memory ownership without starting native detector sessions."""

    @staticmethod
    def detector():
        """Create just the input half of one isolated detector lane."""
        lane = ObjectDetector.__new__(ObjectDetector)
        lane._input_scratch = None
        return lane

    def test_batch_and_scalar_share_only_byte_workspace(self):
        """Batch-only lanes need no extra scalar blob, and retries preserve other slots."""
        detector = self.detector()
        tensor = NanoTensor(detector, 2)
        scratch = tensor.scratch
        self.assertIs(scratch, detector.input_scratch())
        self.assertIsNone(scratch._blob)
        self.assertEqual(scratch.padded.nbytes, 3 * SIDE * SIDE)
        tensor.input.fill(-90)
        slot = tensor.input[1]
        image = np.full((14, 27, 3), (10, 140, 255), dtype=np.uint8)
        self.assertIs(scratch.prepare(image, 7, 14, target=slot), slot)
        self.assertIsNone(scratch._blob)
        saved = slot.copy()
        self.assertIs(scratch.prepare(image, 8, 12), scratch.blob)
        self.assertFalse(np.shares_memory(tensor.input, scratch.blob))
        np.testing.assert_array_equal(slot, saved)
        np.testing.assert_array_equal(tensor.input[0], -90)
        other = self.detector().input_scratch()
        self.assertFalse(np.shares_memory(scratch.padded, other.padded))

    def test_letterbox_matches_previous_pipeline_bitwise(self):
        """Cover shifted padding, cropped rows, all byte values and successive writes."""
        scratch = DetectorInputScratch()
        target = np.empty((3, SIDE, SIDE), np.float32)
        image = np.arange(SIDE * SIDE * 3, dtype=np.uint8).reshape(SIDE, SIDE, 3)
        for h, w, x, y in ((416, 416, 0, 0), (74, 39, 101, 19), (74, 39, 12, 23),
                           (74, 39, 12, 23), (1, 1, 415, 415), (416, 234, 91, 0)):
            pixels = image[:h, :w]
            expected = np.full((SIDE, SIDE, 3), 114, np.uint8)
            expected[y:y+h, x:x+w] = pixels
            normalized = cv2.dnn.blobFromImage(cv2.LUT(expected, PIXEL_LUT))
            target.fill(np.nan)
            scratch.prepare(pixels, x, y, target=target)
            self.assertEqual(target.tobytes(), normalized.tobytes())
            scalar = scratch.prepare(pixels, x, y)
            self.assertEqual(scalar.tobytes(), normalized.tobytes())
            image ^= 255

    def test_invalid_region_rejected_before_writing_slot(self):
        """A cropped view cannot overwrite an adjacent slot on malformed geometry."""
        scratch = DetectorInputScratch()
        target = np.zeros((3, SIDE, SIDE), np.float32)
        for x, y in ((-1, 0), (0, -1), (415, 0), (0, 415)):
            with self.assertRaises(ValueError):
                scratch.prepare(np.zeros((2, 2, 3), np.uint8), x, y, target=target)
        self.assertFalse(target.any())
        image = np.zeros((2, 2, 3), np.uint8)
        for malformed in (target[:1], target.astype(np.uint8)):
            with self.assertRaises(ValueError):
                scratch.prepare(image, 0, 0, target=malformed)
            self.assertFalse(malformed.any())
