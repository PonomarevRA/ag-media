"""Exercise adaptive scene selection with decoded images and Studio's real NanoDet."""

from copy import deepcopy
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from voice_paths import model_path
from voice_studio.core.optional_runtime import runtime_path, runtime_ready


@unittest.skipUnless(runtime_ready("vision"), "Requires Studio vision runtime")
class AdaptiveSceneTests(unittest.TestCase):
    """Check that selection only removes work allowed by the active mode."""

    @classmethod
    def setUpClass(cls):
        """Load the isolated OpenCV runtime used by the video worker."""
        sys.path.insert(0, str(runtime_path("vision")))
        try:
            import cv2
            import numpy as np
            from voice_studio.vision import nano_tensor, scene_objects
            from voice_studio.vision.scene import adaptive
        finally:
            sys.path.pop(0)
        cls.adaptive = adaptive
        cls.detector = scene_objects.ObjectDetector
        cls.np = np
        cls.cv = cv2
        cls.addClassCleanup(cv2.setNumThreads, cv2.getNumThreads())
        cv2.setNumThreads(1)

    def setUp(self):
        """Write flat JPEGs so an absolute one-level shift survives decoding."""
        self.enterContext(patch.dict(os.environ, AG_MEDIA_PILOT="1", AG_MEDIA_PILOT_EVENTS="",
                                     AG_MEDIA_NANODET_BATCH="2"))
        self.enterContext(patch.object(self.adaptive, "is_replacement", return_value=False))
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.samples = []
        for index in range(16):
            self.samples.append(dict(shot=0, objects=True, sectors=False, ocr=True,
                                     timeMs=100 * index, sourceFrame=index * 3))
            self.write_frame(index, 100 + index % 2)
        self.request = dict(samples=self.samples, objectSampling="basic")

    def write_frame(self, index, level, *, flash=False):
        """Encode a static background with an optional one-frame local edit."""
        image = self.np.full((96, 128, 3), level, dtype=self.np.uint8)
        if flash:
            image[21:27, 24:26] = 230
        self.assertTrue(self.cv.imwrite(str(self.folder / f"{index:04}.jpg"), image))

    def select(self, mode, *, tracking=False):
        """Collect the rows delivered to the foreground scene processor."""
        with patch.dict(os.environ, AG_MEDIA_ADAPTIVE_FRAMES=mode), \
                patch.object(self.adaptive.frame_batch, "batch_width", return_value=1):
            return [row for _, row, *_ in self.adaptive.scene_samples(
                self.folder, self.request, self.detector_stub(), set(), tracking)]

    @staticmethod
    def detector_stub():
        """Use a minimal detector contract for scalar tests without model calls."""
        from types import SimpleNamespace
        return SimpleNamespace(reuse_views=True, enable_primary_history=lambda: None)

    def test_quiet_minimum_and_timeline(self):
        """Preserve both ends, all OCR times and ten checks even in a long flat shot."""
        original = deepcopy(self.samples)
        observed = self.select("quiet")
        self.assertEqual(self.samples, original)
        self.assertEqual(len(observed), len(original))
        self.assertEqual([dict(row, objects=True) for row in observed], original)
        self.assertTrue(observed[0]["objects"] and observed[-1]["objects"])
        self.assertEqual(sum(row["objects"] for row in observed), 10)
        for left, right in zip(observed, observed[1:]):
            self.assertTrue(left["objects"] or right["objects"])
        for mode in ("exact", "0", "bogus"):
            self.assertEqual(self.select(mode), original)
        self.assertEqual(self.select("quiet", tracking=True), original)

    def test_local_ui_and_cues(self):
        """Guard a single-frame UI flash, face, explicit change and anchor."""
        self.write_frame(1, 101, flash=True)
        self.samples[2]["changeRegions"] = [{"box": [0, 0, 1, 1]}]
        self.samples[3]["anchor"] = True
        self.samples[4]["faces"] = [[0, 1, 2, 3]]
        self.samples[5]["phase"] = "early"
        self.samples[6]["transientObjectChecks"] = [True]
        observed = self.select("quiet")
        self.assertEqual(observed[:7], self.samples[:7])
        self.assertTrue(any(not row["objects"] for row in observed[7:]))

    def test_one_pixel_breaks_global_shift(self):
        """A low-contrast local edit cannot qualify as a scene-wide exposure shift."""
        image = self.np.full((40, 42, 3), 100, dtype=self.np.uint8)
        for delta in (-2, -1, 1, 2):
            shifted = image.astype("int16") + delta
            shifted = shifted.astype("uint8")
            self.assertTrue(self.adaptive._exposure_only(image, shifted))
            shifted[22, 23, 1] = 100
            self.assertFalse(self.adaptive._exposure_only(image, shifted))
        self.assertFalse(self.adaptive._exposure_only(image, image + 3))

    def test_sparse_clock_and_replacement_provider(self):
        """Keep all samples on sparse clocks and with external detection policies."""
        for index, row in enumerate(self.samples):
            row["timeMs"] = 1100 * index
        self.assertEqual(self.select("quiet"), self.samples)
        for index, row in enumerate(self.samples):
            row["timeMs"] = 100 * index
        with patch.object(self.adaptive, "is_replacement", return_value=True):
            self.assertEqual(self.select("quiet"), self.samples)

    def test_boundaries_and_missing_frames(self):
        """Reject comparisons across shot cuts, clock gaps and unavailable inputs."""
        self.samples[0]["shot"] = -1
        self.samples[1]["timeMs"] = -2000
        self.samples[3]["supplementalOnly"] = True
        (self.folder / "0005.jpg").unlink()
        observed = self.select("quiet")
        self.assertEqual(observed[:6], self.samples[:3] + self.samples[4:7])
        self.assertEqual(len(observed), len(self.samples) - 1)

    def test_eager_batch_repeats(self):
        """Count real model runs and verify unchanged proposals and per-frame checks."""
        weights = model_path("vision", "nanodet.onnx")
        if not weights.is_file():
            self.skipTest("Requires Studio NanoDet")
        for index in range(len(self.samples)):
            self.write_frame(index, 100, flash=index == 5)
            self.samples[index]["shot"] = index // 8
        selected, _ = self.adaptive._candidates(self.folder, self.samples, False)
        self.assertTrue({0, 5, 6, 7, 8, 15}.isdisjoint(selected))
        results = []
        for mode, reuse in (("0", "0"), ("exact", "0"), ("exact", "1")):
            detector = self.detector(weights, reuse_views=True)
            frames = []
            with patch.dict(os.environ, AG_MEDIA_ADAPTIVE_FRAMES=mode, AG_MEDIA_SCENE_REUSE=reuse), \
                    patch.object(self.adaptive.frame_batch, "batch_width", return_value=2):
                for index, row, _, image, _ in self.adaptive.scene_samples(
                        self.folder, self.request, detector, set(), False):
                    if index in (0, 8):
                        detector.clear_view_cache()
                    frames.append((row, detector.detect(image, sectors=False)))
            results.append((frames, detector.model_runs, detector.cache_hits))
        baseline, optimized, history = results
        self.assertEqual(baseline[0], history[0])
        self.assertEqual(history[1:], (3, 13))
        self.assertEqual(baseline[0], optimized[0])
        self.assertEqual(baseline[2], optimized[2])
        self.assertEqual(baseline[1], 16)
        self.assertEqual(optimized[1], 6)
