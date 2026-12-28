"""Pixel contracts shared by agents and the visual contour layer."""

import base64
from unittest import TestCase, skipIf

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None


def rectangle(x, y, w, h):
    """Return one normalized polygon with a known pixel footprint."""
    return [[x, y], [x+w, y], [x+w, y+h], [x, y+h]]


@skipIf(cv2 is None, "Requires the optional vision runtime")
class RasterMasks(TestCase):
    def bitmap(self, mask):
        """Restore a cropped result in the screen coordinates of a 100 by 80 video."""
        x, y, w, h = mask["pixelBox"]
        png = np.frombuffer(base64.b64decode(mask["pngBase64"]), dtype=np.uint8)
        crop = cv2.imdecode(png, cv2.IMREAD_GRAYSCALE)
        self.assertEqual(crop.shape, (h, w))
        self.assertTrue(set(np.unique(crop)) <= {0, 255})
        image = np.zeros((80, 100), dtype=np.uint8)
        image[y:y+h, x:x+w] = crop
        return image

    def test_lips_exclude_opening_even_on_frame_edge(self):
        """A hole belongs to the mouth and cannot also be part of the lips."""
        from voice_studio.workers.face_motion_raster import rasterize

        inner = rectangle(.5, .4, .2, .2)
        lips = {"outer": rectangle(.3, .2, .7, .8), "holes": [inner]}
        encoded = rasterize(lips, 100, 80)
        self.assertEqual(encoded["pixelBox"], [30, 16, 70, 64])
        ring = self.bitmap(encoded)
        mouth = self.bitmap(rasterize({"outer": inner}, 100, 80))
        self.assertEqual(ring[-1, -1], 255)
        self.assertEqual(mouth[40, 60], 255)
        self.assertFalse(np.any(ring & mouth))

    def test_only_changed_pixels_and_only_with_a_prior_observation(self):
        """Project both frames into one canvas before comparing movement."""
        from voice_studio.workers.face_motion_raster import encode_masks

        options = dict(width=100, height=80, detail="motion_png", parts=["leftEye", "mouth"])
        a = {"masks": {"leftEye": {"outer": rectangle(.2, .25, .3, .25)}}}
        b = {"masks": {"leftEye": {"outer": rectangle(.4, .25, .3, .25)},
                       "mouth": {"outer": rectangle(.45, .7, .1, .1)}}}
        self.assertEqual(encode_masks(a, options)["masks"], {})
        diff = encode_masks(b, options, a)["masks"]
        self.assertEqual(set(diff), {"leftEye"})
        expected = np.zeros((80, 100), dtype=np.uint8)
        expected[20:41, 20:40] = 255
        expected[20:41, 51:71] = 255
        np.testing.assert_array_equal(self.bitmap(diff["leftEye"]), expected)
        self.assertFalse(self.bitmap(encode_masks(a, options, a)["masks"]["leftEye"]).any())

    def test_crop_mapping_preserves_per_landmark_quality(self):
        """Keep zero and missing scores distinct when mapping a crop to the source."""
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from importlib.util import find_spec

        if find_spec("mediapipe") is None:
            self.skipTest("Requires the optional MediaPipe runtime")
        from voice_studio.workers import face_motion_worker as worker

        image = np.zeros((100, 200, 3), dtype=np.uint8)
        points = [SimpleNamespace(x=.5, y=.5) for _ in range(478)]
        points[145].visibility = 0.
        points[13].presence = .1
        model = Mock()
        model.detect.return_value = SimpleNamespace(face_landmarks=[points], facial_transformation_matrixes=[])
        with patch.object(worker, "measure_face", return_value=None) as measure:
            worker.observations(image, model, None, {"region": [.1, .1, .5, .6], "maxFaces": 1})
        mapped = measure.call_args.args[0]
        self.assertEqual((mapped[1].x, mapped[1].y), (.35, .4))
        self.assertEqual(mapped[145].visibility, 0.)
        self.assertEqual(mapped[13].presence, .1)
        self.assertIsNone(mapped[1].presence)
        self.assertIsNone(mapped[1].visibility)
