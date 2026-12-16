"""Verify optional container SDK wiring at the Studio/OpenCV boundary."""
import os
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from voice_studio.vision import container_compute

try:
    import cv2
    import numpy as np
    from ag_container.adaptive import AdaptiveGraph
    from voice_studio.vision.scene_objects import ObjectDetector
except ImportError:
    AdaptiveGraph = None


class OptInTests(TestCase):
    """Never require a second installation for ordinary Studio use."""

    def test_default_and_missing_sdk(self):
        """An unavailable optional package leaves the default detector functional."""
        detector = Mock(compute=None)
        with patch.dict(os.environ, AG_MEDIA_PILOT="1", AG_CONTAINER_ADAPTIVE=""):
            container_compute.attach(detector)
            self.assertIsNone(detector.compute)
        with patch.dict(os.environ, AG_MEDIA_PILOT="1", AG_CONTAINER_ADAPTIVE="on"), patch.dict(
                "sys.modules", {"ag_container.adaptive": None}):
            container_compute.attach(detector)
            self.assertIsNone(detector.compute)


@skipUnless(AdaptiveGraph is not None, "requires the adaptive SDK and NumPy")
class IntegrationTests(TestCase):
    """Exercise the same scene-local cache across real OpenCV forks."""

    @skipUnless(os.getenv("AG_MEDIA_LOOP_MODEL"), "provide the local NanoDet export")
    def test_fork_isolation_and_reference(self):
        """Private nets share only pure results. An independent recheck still runs."""
        from pathlib import Path
        with patch.dict(os.environ, AG_MEDIA_PILOT="1", AG_CONTAINER_ADAPTIVE="on",
                        AG_MEDIA_NANODET_PROVIDER="opencv", AG_MEDIA_GRAPH="off"):
            detector = ObjectDetector(Path(os.environ["AG_MEDIA_LOOP_MODEL"]))
            container_compute.attach(detector)
            sibling = detector.fork()
            self.assertIsNot(sibling.net, detector.net)
            self.assertIs(detector.compute, sibling.compute)
            image = np.zeros((192, 416, 3), np.uint8)
            expected = detector.detect_resized_view(image, False)
            self.assertEqual(sibling.detect_resized_view(image.copy(), False), expected)
            for portion in ("letterbox", "heads"):
                self.assertEqual(detector.compute.stats()["stages"][portion]["hits"], 1)
            sibling.reference_heads(np.zeros((1, 3, 416, 416), np.float32))
            self.assertEqual(detector.compute.stats()["stages"]["heads"]["calls"], 2)
            sibling.detect_resized_view(image + 1, False)
            self.assertEqual(detector.compute.stats()["stages"]["heads"]["runs"], 2)
            other = ObjectDetector(detector.weights)
            container_compute.attach(other)
            self.assertEqual(other.compute.stats()["cache"]["entries"], 0)
