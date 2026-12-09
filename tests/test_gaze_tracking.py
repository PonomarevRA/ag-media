"""Verify directional geometry and exact-clock gaze stabilization."""

from math import isclose, sin, radians
from types import SimpleNamespace
from unittest import TestCase

from voice_studio.vision.gaze_tracking import EYES, gaze_angles, measure_gaze, stabilize_tracks
from voice_studio.vision.head_pose import pose_angles


def landmarks(horizontal=(.5, .5), down=0, aperture=6):
    """Construct two open synthetic eyes on a 100 × 80 crop."""
    points = [SimpleNamespace(x=0, y=0) for _ in range(478)]
    for center, indices, fraction in zip((28, 72), EYES, horizontal):
        pixels = (
            (center - 10, 40), (center + 10, 40),
            (center, 40 - aperture / 2), (center, 40 + aperture / 2),
            (center - 10 + 20 * fraction, 40 + aperture * down),
        )
        for index, (x, y) in zip(indices, pixels):
            points[index] = SimpleNamespace(x=x / 100, y=y / 80)
    return points


def timeline(*, cuts=(), gap=None, replacement=None):
    """Build a 40 ms face timeline containing gaps or identity replacements."""
    frames = [[[1, .1, .2, .3, .4, .9, 8]] for _ in range(38)]
    if gap is not None:
        frames[gap].clear()
    if replacement is not None:
        frames[replacement][0][6] = 9
    return {"stepMs": 40, "frames": frames, "shotStartsMs": cuts}


def sample(yaw, *, pitch=0, confidence=.79, fraction=.5):
    """Provide one measured pose and gaze row at an exact track sample."""
    return {"headPose": pose_angles(yaw, pitch),
            "gaze": {**gaze_angles(yaw, pitch), "confidence": confidence,
                     "irisFraction": fraction, "horizontal": "center"}}


class GazeTrackingTests(TestCase):
    def test_gaze_projects_around_the_eye_origin_on_a_portrait_frame(self):
        """Resolve original-frame origin and screen-right/up axes on a non-square image."""
        gaze = measure_gaze(landmarks(), (50, 90, 150, 170), (400, 200, 3), pose_angles(30, 20))
        self.assertEqual(gaze["basis"], "head-and-irises")
        self.assertEqual(gaze["origin"], [.5, .325])
        self.assertEqual(gaze["horizontal"], "center")
        self.assertTrue(isclose(gaze["screenVector"][0], sin(radians(30)), abs_tol=.00001))
        self.assertLess(gaze["screenVector"][1], 0)
        self.assertGreater(gaze["confidence"], .62)

    def test_gaze_follows_coherent_eyes_and_rejects_unreliable_measurements(self):
        """Require both visible irises to agree before combining them with head pose."""
        crop, image, pose = (0, 0, 100, 80), (80, 100, 3), pose_angles(0, 0)
        gaze = measure_gaze(landmarks((.72, .72), .3), crop, image, pose)
        self.assertEqual(gaze["horizontal"], "right")
        self.assertGreater(gaze["screenVector"][0], 0)
        self.assertGreater(gaze["screenVector"][1], 0)
        self.assertIsNone(measure_gaze(landmarks(aperture=1), crop, image, pose))
        self.assertIsNone(measure_gaze(landmarks((.3, .7)), crop, image, pose))
        self.assertNotIn("screenVector", measure_gaze(landmarks(), crop, image, None))

    def test_stabilization_preserves_sample_time_and_raw_observation(self):
        """Reduce jitter at the middle sample using adjacent source-clock observations."""
        rows = [(0, sample(19)), (250, sample(25)), (500, sample(19))]
        stabilize_tracks({(8, 1): rows}, timeline())
        self.assertEqual([stamp for stamp, _ in rows], [0, 250, 500])
        head, gaze = (rows[1][1][key] for key in ("headPose", "gaze"))
        self.assertEqual((head["yawDeg"], head["rawYawDeg"]), (22, 25))
        self.assertEqual((gaze["yawDeg"], gaze["rawYawDeg"]), (22, 25))
        self.assertEqual(gaze["screenVector"], gaze_angles(22, 0)["screenVector"])

    def test_cuts_gaps_and_lost_landmarks_are_not_bridged(self):
        """Abstain at a shot boundary, an occlusion, an ID change or a failed sample."""
        for blocked in (timeline(cuts=(450,)), timeline(gap=8), timeline(replacement=8)):
            rows = [(0, sample(19)), (250, sample(25)), (500, sample(19))]
            stabilize_tracks({(8, 1): rows}, blocked)
            self.assertEqual(rows[1][1]["headPose"]["yawDeg"], 25)
        rows = [(0, sample(19)), (250, {}), (500, sample(19))]
        stabilize_tracks({(8, 1): rows}, timeline())
        self.assertEqual(rows[1][1], {})

    def test_fast_turn_is_kept_and_only_low_quality_outliers_are_restrained(self):
        """Distinguish a sustained head turn or strong quick glance from iris noise."""
        cases = ((24, 24, .8, 24), (-20, -20, .65, -20), (24, 4, .65, 2), (24, 4, .8, 24))
        for middle, last, confidence, expected in cases:
            with self.subTest(middle=middle, last=last, confidence=confidence):
                rows = [(0, sample(0)), (250, sample(middle, confidence=confidence)), (500, sample(last))]
                stabilize_tracks({(8, 1): rows}, timeline())
                self.assertAlmostEqual(rows[1][1]["gaze"]["yawDeg"], expected)
