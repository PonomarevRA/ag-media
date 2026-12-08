"""Check frame ownership at the activity worker's reuse boundary."""

from importlib.util import find_spec
import io
from unittest import TestCase, skipUnless


@skipUnless(find_spec("cv2") and find_spec("numpy"), "optional Studio vision runtime")
class ActivityFramesTests(TestCase):
    def test_spool_returns_owned_representative_beside_reusable_scratch(self):
        """Reading a later frame cannot change an earlier representative or its bytes."""
        import numpy as np

        from voice_studio.vision.activity.frames import GrayFrames

        frames = GrayFrames(io.BytesIO(), 8, 7)
        first = np.arange(56, dtype=np.uint8).reshape(7, 8)
        second = np.flipud(first).copy()
        frames.append(first)
        frames.append(second)

        retained = frames[0]
        scratch = np.empty_like(first)
        target = memoryview(scratch).cast("B")
        frames.read_into(0, target)
        np.testing.assert_array_equal(first, scratch)
        frames.read_into(1, target)
        np.testing.assert_array_equal(second, scratch)
        np.testing.assert_array_equal(first, retained)
        with self.assertRaises(ValueError):
            frames.read_into(0, target[:-1])
