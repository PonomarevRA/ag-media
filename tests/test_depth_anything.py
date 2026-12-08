"""Qualify depth evidence, occlusion rejection and background source invariants."""

from importlib.util import find_spec
from pathlib import Path
from unittest import TestCase, skipUnless
from unittest.mock import patch

from voice_studio.vision.depth_anything import DepthPass, DepthUnavailable, model_dimensions


class InferenceContractTests(TestCase):
    def test_patch_grid_and_fixed_input(self):
        """Respect fixed shapes and bound dynamic inference for extreme inputs."""
        self.assertEqual(model_dimensions((720, 1280, 3), [1, 3, None, None]), (518, 294))
        self.assertEqual(model_dimensions((720, 1280, 3), [1, 3, 392, 518]), (518, 392))
        self.assertLessEqual(max(model_dimensions((40, 40000, 3), [1, 3, None, None])), 1036)

    def test_disabled_missing_and_inference_error(self):
        """Missing weights and an invalid frame have distinct machine-readable states."""
        with patch("voice_studio.vision.depth_anything.model_stamp", return_value=None):
            self.assertEqual(DepthPass(enabled=False).report()["status"], "disabled")
            self.assertEqual(DepthPass().report()["status"], "unavailable")
        class InvalidWeights:
            def estimate(self, image):
                raise DepthUnavailable("weights-integrity")

        pilot = DepthPass(estimator=InvalidWeights())
        self.assertIsNone(pilot.estimate(None))
        self.assertFalse(pilot.available)
        self.assertEqual(pilot.report()["reason"], "weights-integrity")


@skipUnless(find_spec("cv2") and find_spec("numpy"), "optional Studio vision runtime")
class DepthEvidenceTests(TestCase):
    def test_overlap_uses_exclusive_depth_and_avoids_contained_box(self):
        """Handle distinct occluding regions and reject ambiguous same-surface boxes."""
        import numpy as np
        from voice_studio.vision.depth_scene import candidates, order_pair

        face = [.24, .20, .35, .40]
        frame = {"objects": [
            {"label": "door", "box": [.42, .16, .40, .52]},
            {"label": "hat", "box": [.30, .25, .12, .10]},
        ]}
        pairs = candidates(frame, [face])
        self.assertEqual(len(pairs), 1)
        near = np.full((120, 160), .20, dtype=np.float32)
        near[:, :67] = .80
        result = order_pair(near, *pairs[0])
        self.assertEqual(result["front"]["kind"], "face")
        self.assertEqual(result["behind"]["label"], "door")
        self.assertAlmostEqual(result["separation"], .60)
        self.assertIsNone(order_pair(np.full_like(near, .50), *pairs[0]))

    def test_scene_pass_keeps_a_bounded_sample_budget(self):
        """Run inference on qualifying frames including both ends, with no detections added."""
        import cv2
        import numpy as np
        from voice_studio.vision.depth_scene import MAX_DEPTH_FRAMES, annotate_depth

        class Estimator:
            def estimate(self, image):
                proximity = np.full(image.shape[:2], .2, np.float32)
                proximity[:, :67] = .8
                return proximity

        frames = [{"sourceFrame": index, "objects": [{"label": "door", "box": [.42, .16, .40, .52]}]}
                  for index in range(20)]
        samples = [{"sourceFrame": index, "faces": [[.24, .20, .35, .40]]} for index in range(20)]
        with patch.object(cv2, "imread", return_value=np.zeros((120, 160, 3), np.uint8)):
            report = annotate_depth(frames, samples, Path("."), cv2, pilot=DepthPass(estimator=Estimator()))
        self.assertEqual(report["frames"], MAX_DEPTH_FRAMES)
        self.assertTrue(report["enabled"])
        self.assertEqual(sum(frame.get("depthMeasured", False) for frame in frames), MAX_DEPTH_FRAMES)
        self.assertEqual(report["pairs"], MAX_DEPTH_FRAMES)
        self.assertEqual(report["candidateFrames"], len(frames))
        self.assertTrue(frames[0].get("depthPairs") and frames[-1].get("depthPairs"))
        self.assertTrue(all(len(frame["objects"]) == 1 for frame in frames))

    def test_patch_guide_ignores_masked_depth_and_preserves_exterior(self):
        """Only use observed depth to guide patch selection in the missing area."""
        import numpy as np
        from voice_studio.vision.background_repair import background_depth_guide, repair_background

        frame = np.random.default_rng(4).integers(0, 256, (100, 164, 3), dtype=np.uint8)
        hole = np.zeros(frame.shape[:2], bool)
        hole[30:66, 55:98] = True
        depth = np.broadcast_to(np.linspace(0, .8, 164, dtype=np.float32), hole.shape).copy()
        guide = background_depth_guide(depth, hole)
        depth[hole] = 1
        self.assertTrue(np.array_equal(guide, background_depth_guide(depth, hole)))
        self.assertTrue(np.array_equal(guide[~hole], depth[~hole]))
        self.assertLess(guide[hole].max(), 1)
        baseline = repair_background(frame, hole, [], 0, True)
        assisted = repair_background(frame, hole, [], 0, True, relative_depth=depth)
        self.assertTrue(np.array_equal(assisted[0][~hole], frame[~hole]))
        self.assertTrue(np.array_equal(assisted[2], baseline[2]))
        self.assertTrue(np.array_equal(assisted[4], baseline[4]))
        self.assertFalse(np.array_equal(assisted[0][hole], baseline[0][hole]))
