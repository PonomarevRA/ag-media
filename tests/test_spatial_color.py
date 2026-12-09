"""Check that local colour hints remain subordinate to measured model evidence."""

from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import patch

HAS_VISION = find_spec("cv2") is not None and find_spec("numpy") is not None


@skipUnless(HAS_VISION, "optional Studio vision runtime")
class SpatialColorTests(TestCase):
    def test_local_face_change_and_broad_flash(self):
        """The mouth zone can request a check while a global light shift abstains."""
        import numpy as np
        from voice_studio.vision.spatial_color import face_grid_changes

        base = np.full((8, 8, 3), 110, np.float32)
        motion = base.copy()
        motion[5:7, 3:5, 1] += 18
        self.assertEqual(face_grid_changes(base, motion), (False, True))
        self.assertEqual(face_grid_changes(base, base + [24, 0, 0]), (False, False))
        self.assertEqual(face_grid_changes(base, base + [0, 14, 0]), (False, False))

    def test_repeated_chroma_hint_needs_independent_model_votes(self):
        """Localized changes can route uncertain speech, but cannot classify it."""
        import numpy as np
        from voice_studio.vision.active_speaker_changes import recheck_activity

        video = np.zeros((36, 112, 112), dtype=np.uint8)
        audio = np.zeros((144, 13))
        scores = np.array([.4] * 14 + [-.2] * 22)
        for events, positive, expected in (([7], True, 0), ([7, 10], True, 1), ([7, 10], False, 1)):
            with self.subTest(events=events, positive=positive):
                result, called = recheck_activity(
                    video, audio, scores, 0, 36, 24, lambda clip, _: np.full(len(clip), .8 if positive else -.8),
                    color_changes=events, allow_pixel=False)
                self.assertEqual(called, expected)
                self.assertEqual(result is not scores, expected == 1 and positive)

    def test_expression_color_check_does_not_displace_periodic_frame(self):
        """Measure a changed face between periodic frames using the same classifier."""
        import numpy as np
        from voice_studio.vision.facial_expression_model import ExpressionClassifier

        class Network:
            """Return a stable reference label for every actual inference."""
            def setInput(self, blob, name):
                pass

            def forward(self, name):
                return np.array([0, 0, 0, 8, 0, 0, 0])

        classifier = ExpressionClassifier(None)
        classifier.network = Network()
        frame = np.full((100, 100, 3), 120, dtype=np.uint8)
        detection = [20, 20, 50, 50, 35, 35, 55, 35, 45, 45, 35, 60, 55, 60, .99]
        with patch("voice_studio.vision.facial_expression_model.aligned_blob", return_value=None):
            classifier.observe(0, frame, detection, 1)
            classifier.observe(5, frame, detection, 1, color_change=True)
            classifier.observe(8, frame, detection, 1, color_change=True)
            classifier.observe(12, frame, detection, 1)
        rows = classifier.data({1: 1})["samples"]
        self.assertEqual([row["timeMs"] for row in rows], [0, 200, 480])
        self.assertEqual(rows[1]["sampleBasis"], "localized-color-change")

    def test_profile_crop_grid_detects_clipping_independent_of_skin_tone(self):
        """A uniformly dark exposed crop and a clipped quadrant are distinct cases."""
        import numpy as np
        from voice_studio.vision.spatial_color import clipped_face_cells

        exposed = np.full((48, 48), 52, np.uint8)
        self.assertEqual(clipped_face_cells(exposed), 0)
        exposed[:24, :24] = 255
        self.assertEqual(clipped_face_cells(exposed), 4)

    def test_spatial_object_colors_survive_same_global_distribution(self):
        """Equal palettes can have different spatial patterns in supported object cells."""
        import numpy as np
        from voice_studio.vision.spatial_color import grid_color_conflict, lab_cells, object_grid_metrics

        sample = np.zeros((64, 64, 3), dtype=np.uint8)
        sample[:, :32] = [230, 40, 45]
        sample[:, 32:] = [10, 45, 210]
        mask = np.ones((64, 64), dtype=bool)
        first = lab_cells(sample, 4, mask)
        second = lab_cells(sample[:, ::-1], 4, mask)
        self.assertFalse(grid_color_conflict(object_grid_metrics(first, first)))
        conflict = object_grid_metrics(first, second)
        self.assertEqual(conflict["colorGridCells"], 16)
        self.assertTrue(grid_color_conflict(conflict))
        small = mask & (np.indices(mask.shape)[0] < 16)
        self.assertEqual(object_grid_metrics(first, lab_cells(sample, 4, small)), {})

    def test_weak_chroma_routes_one_extra_detector_frame_without_flash(self):
        """Collect an exact frame for a weak local colour change below per-pixel threshold."""
        from io import BytesIO
        from types import SimpleNamespace
        import numpy as np
        from voice_studio.vision.frame_changes import SIDE, augment_plan, clock_rows, fill_color_slots, scan_pixels
        from voice_studio.vision.frame_graphics import GraphicTracker

        baseline = np.full((SIDE, SIDE, 3), 100, dtype=np.uint8)
        changed = baseline.copy()
        changed[144:168, 144:168] = [90, 100, 110]
        flash = np.full_like(baseline, 120)
        stream = SimpleNamespace(stdout=BytesIO(b"".join(frame.tobytes() for frame in (baseline, changed, baseline, flash))))
        candidates = []
        samples, _, _, _, _ = scan_pixels(stream, 24, GraphicTracker(), color_samples=candidates)
        self.assertFalse(samples)
        self.assertEqual([row[0] for row in candidates], [1, 2])
        clock = list(enumerate((0, 40, 80, 120)))
        _, signal = fill_color_slots([], clock_rows(candidates, clock, ()))
        self.assertEqual([row["sourceFrame"] for row in signal], [1])
        plan = []
        augment_plan(plan, clock, (), {"mode": "objects", "status": "ok", "colorObjectRows": signal})
        self.assertEqual((plan[0]["timeMs"], plan[0]["changeTrigger"]), (40, "local-color-grid"))
        self.assertFalse(plan[0]["ocr"])

    def test_color_replaces_at_most_one_optional_object_witness(self):
        """An already full second retains its cap and three original object witnesses."""
        from voice_studio.vision.frame_changes import fill_color_slots

        def row(stamp, pixels, box):
            return {"startMs": stamp, "sourceFrame": stamp, "regions": [{"box": box, "changedPixels": pixels}]}

        baseline = [row(stamp, pixels, [.2, .2, .1, .1])
                    for stamp, pixels in ((100, 100), (200, 50), (300, 120), (400, 130))]
        duplicate = row(120, 40, [.2, .2, .1, .1])
        local = row(140, 40, [.6, .5, .1, .1])
        remained, reserved = fill_color_slots(baseline, [duplicate, local, row(540, 80, [.6, .5, .1, .1])])
        self.assertEqual([item["startMs"] for item in remained], [100, 300, 400])
        self.assertEqual(reserved, [local])
