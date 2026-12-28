"""Check mask geometry and binocular evidence without a MediaPipe installation."""

import json
from math import cos, pi, sin
from types import SimpleNamespace
from unittest import TestCase

from voice_studio.vision.face_motion_geometry import (
    FACE, LEFT_EYE, LIPS, MOUTH, RIGHT_EYE, measure_face, motion_delta,
)

WIDTH, HEIGHT = 400, 300
FRONTAL = {"yawDeg": 0, "pitchDeg": 0}


def _ellipse(points, indices, cx, cy, rx, ry, phase=pi):
    """Sample an ordered pixel ellipse into normalized landmarks for a 4:3 frame."""
    for step, index in enumerate(indices):
        angle = phase + step * 2 * pi / len(indices)
        points[index] = SimpleNamespace(x=(cx + rx * cos(angle)) / WIDTH,
                                        y=(cy + ry * sin(angle)) / HEIGHT)


def _eye(points, contour, iris, cx, span=40, gap=14, fraction=.5, down=0):
    """Position both lids and the iris independently to exercise visibility checks."""
    _ellipse(points, contour, cx, 120, span / 2, gap / 2)
    x, y = cx + span * (fraction - .5), 120 + down * gap
    points[iris] = SimpleNamespace(x=x / WIDTH, y=y / HEIGHT)
    _ellipse(points, range(iris + 1, iris + 5), x, y, span / 5, span / 5, phase=0)


def landmarks(mouth_gap=12, eye_gap=14):
    """Build a sparse 478-point face, leaving every unused landmark absent."""
    points = [None] * 478
    _ellipse(points, FACE, 200, 150, 110, 130, phase=-pi / 2)
    _ellipse(points, LIPS, 200, 200, 45, 18)
    _ellipse(points, MOUTH, 200, 200, 35, mouth_gap / 2)
    _eye(points, LEFT_EYE, 468, 155, gap=eye_gap)
    _eye(points, RIGHT_EYE, 473, 245, gap=eye_gap)
    return points


def _measure(points, pose=FRONTAL):
    """Use the oriented, full-frame dimensions shared by the geometric fixtures."""
    return measure_face(points, WIDTH, HEIGHT, pose)


class FaceMotionGeometryTests(TestCase):
    def test_full_face_screen_sides_lip_hole_and_gaze(self):
        """Keep the measured landmark cycles and separate inner mouth from lip tissue."""
        points = landmarks()
        result = _measure(points, {"yawDeg": 18, "pitchDeg": 12})
        self.assertEqual(result["warnings"], [])
        masks, metrics, gaze = result["masks"], result["metrics"], result["gaze"]
        self.assertEqual(set(masks), {"face", "lips", "mouth", "leftEye", "rightEye", "leftIris", "rightIris"})
        self.assertEqual(masks["lips"]["holes"], [masks["mouth"]["outer"]])
        for name, index, count in (("face", 10, 36), ("leftEye", 33, 16), ("rightEye", 362, 16),
                                   ("lips", 61, 20), ("mouth", 78, 20)):
            self.assertEqual(len(masks[name]["outer"]), count)
            self.assertAlmostEqual(masks[name]["outer"][0][0], points[index].x, places=6)
        self.assertAlmostEqual(metrics["mouthOpen"], 12 / 90, places=6)
        self.assertEqual(metrics["leftEyeOpen"], .35)
        self.assertEqual(metrics["rightIrisX"], .5)
        self.assertEqual(gaze["origin"], [.5, .4])
        self.assertTrue(gaze["estimated"])
        self.assertGreaterEqual(gaze["confidence"], .55)
        self.assertGreater(gaze["screenVector"][0], 0)
        self.assertLess(gaze["screenVector"][1], 0)
        json.dumps(result, allow_nan=False)

    def test_iris_stops_at_lids(self):
        """A fitted iris extends behind the lids, its output mask stays inside the visible eye."""
        masks = _measure(landmarks(eye_gap=8))["masks"]
        for x, y in masks["leftIris"]["outer"]:
            radius = ((x * WIDTH - 155) / 20) ** 2 + ((y * HEIGHT - 120) / 4) ** 2
            self.assertLessEqual(radius, 1.0001)

    def test_blink_and_closed_mouth_keep_motion_evidence(self):
        """A blink and mouth closure yield zero gaps without inventing visible openings."""
        points = landmarks(mouth_gap=0)
        _eye(points, LEFT_EYE, 468, 155, gap=0)
        face = _measure(points)
        self.assertEqual(face["metrics"]["leftEyeOpen"], 0)
        self.assertEqual(face["metrics"]["mouthOpen"], 0)
        self.assertEqual(face["masks"]["lips"]["holes"], [])
        self.assertEqual(set(face["masks"]), {"face", "lips", "rightEye", "rightIris"})
        self.assertIsNone(face["gaze"])

    def test_malformed_eye_or_iris_only_removes_unsupported_measurements(self):
        """Decline fabricated masks for missing, nonfinite, tiny and explicitly hidden landmarks."""
        for issue in ("missing", "nonfinite", "occluded", "tiny", "outside", "degenerate"):
            with self.subTest(issue=issue):
                points = landmarks()
                if issue == "missing":
                    points[469] = None
                elif issue == "nonfinite":
                    points[159].y = float("nan")
                elif issue == "occluded":
                    points[145].visibility = 0
                elif issue == "tiny":
                    _eye(points, LEFT_EYE, 468, 155, span=8, gap=3)
                elif issue == "outside":
                    points[468].y = .8
                else:
                    points[470] = points[472]
                face = _measure(points)
                self.assertIsNone(face["gaze"])
                self.assertNotIn("leftIris", face["masks"])
                self.assertIn("rightIris", face["masks"])
                self.assertIn("mouth", face["masks"])
                self.assertTrue(face["warnings"])
                json.dumps(face, allow_nan=False)
        face = _measure(landmarks()[:468])
        self.assertEqual(set(face["masks"]), {"face", "lips", "mouth", "leftEye", "rightEye"})

    def test_profile_overlapping_eyes_and_missing_pose(self):
        """Suppress the far eye in profile and reject an unsupported binocular vector."""
        for yaw, hidden, visible in ((65, "right", "left"), (-55, "left", "right")):
            face = _measure(landmarks(), {"yawDeg": yaw, "pitchDeg": 5})
            self.assertIsNone(face["gaze"])
            self.assertNotIn(hidden + "Eye", face["masks"])
            self.assertNotIn(hidden + "Iris", face["masks"])
            self.assertIn(visible + "Eye", face["masks"])
            self.assertNotIn(visible + "Iris", face["masks"])
            self.assertIn("face-profile", face["warnings"])
        points = landmarks()
        _eye(points, RIGHT_EYE, 473, 165)
        self.assertEqual(set(_measure(points)["masks"]), {"face", "lips", "mouth"})
        for pose in (None, {}, {"yawDeg": float("inf"), "pitchDeg": 0}, {"yawDeg": 0, "pitchDeg": 55}):
            face = _measure(landmarks(), pose)
            self.assertIsNone(face["gaze"])
            self.assertIn("leftEye", face["masks"])
            json.dumps(face, allow_nan=False)

    def test_low_confidence_or_disagreeing_eyes_have_no_gaze(self):
        """Even two visible iris contours may not support a reliable direction."""
        for span, fraction in ((12, .585), (40, .72)):
            points = landmarks()
            _eye(points, LEFT_EYE, 468, 155, span, span / 4, 1 - fraction, .23)
            _eye(points, RIGHT_EYE, 473, 245, span, span / 4, fraction, -.23)
            face = _measure(points)
            self.assertIn("leftIris", face["masks"])
            self.assertIn("rightIris", face["masks"])
            self.assertIsNone(face["gaze"])
            self.assertIn("gaze-unreliable", face["warnings"])

    def test_clipping_and_invalid_oval(self):
        """Clip only a legitimate oval and preserve independently visible features."""
        points = landmarks()
        for point in points:
            if point:
                point.x -= .36
        face = _measure(points)
        self.assertEqual(face["box"][0], 0)
        self.assertIn("face-clipped", face["warnings"])
        self.assertNotIn("leftEye", face["masks"])
        self.assertIn("rightEye", face["masks"])
        self.assertIsNone(face["gaze"])
        for mask in face["masks"].values():
            self.assertTrue(all(0 <= v <= 1 for pair in mask["outer"] for v in pair))
        points[10].y = float("nan")
        for invalid in (points, [], None, [SimpleNamespace(x=.5, y=.5)] * 478):
            self.assertIsNone(_measure(invalid))
        self.assertIsNone(measure_face(landmarks(), 0, 300))

    def test_turn_preserves_supported_lips_and_visible_eye_beyond_oval(self):
        """A jawline projected through part of a lip or lid must not truncate those contours."""
        points = landmarks()
        for index in (*LIPS, *MOUTH):
            points[index].x -= .21
        _eye(points, LEFT_EYE, 468, 102)
        face = _measure(points, {"yawDeg": -32, "pitchDeg": -6})
        masks = face["masks"]
        self.assertEqual(masks["lips"]["outer"][0][0], round(points[61].x, 6))
        self.assertEqual(masks["lips"]["holes"], [masks["mouth"]["outer"]])
        self.assertEqual(masks["leftEye"]["outer"][0][0], round(points[33].x, 6))
        for index in (*LIPS, *MOUTH):
            points[index].x -= .14
        self.assertNotIn("lips", _measure(points)["masks"])

    def test_bad_inner_edge_does_not_fill_in_lips(self):
        """A missing or displaced inner lip cannot safely be covered with a solid shape."""
        for substitute in (None, SimpleNamespace(x=.8, y=.8)):
            points = landmarks()
            points[13] = substitute
            face = _measure(points)
            self.assertNotIn("lips", face["masks"])
            self.assertNotIn("mouth", face["masks"])
            self.assertNotIn("mouthOpen", face["metrics"])
            self.assertIn("leftEye", face["masks"])

    def test_collapsed_landmarks_do_not_hide_a_valid_eye_or_imply_closure(self):
        """Discard a detached eye and a collapsed inner mouth independently."""
        points = landmarks()
        for index in RIGHT_EYE:
            points[index] = SimpleNamespace(x=0, y=0)
        for index in MOUTH:
            points[index] = SimpleNamespace(x=.5, y=200 / HEIGHT)
        face = _measure(points)
        self.assertEqual(set(face["masks"]), {"face", "leftEye", "leftIris"})
        self.assertNotIn("mouthOpen", face["metrics"])
        self.assertIsNone(face["gaze"])

    def test_singular_outliers_cannot_pull_contours_across_the_frame(self):
        """A single bad vertex invalidates local measurements, even when the anchors agree."""
        for index in (7, 33, 39, 17, 61, 10, 454):
            with self.subTest(index=index):
                points = landmarks()
                points[index] = SimpleNamespace(x=.02, y=.97)
                face = _measure(points)
                if index in FACE:
                    self.assertIsNone(face)
                    continue
                self.assertTrue(face["warnings"])
                self.assertIn("rightIris", face["masks"])
                if index in LEFT_EYE:
                    self.assertNotIn("leftEye", face["masks"])
                    self.assertNotIn("leftIris", face["masks"])
                    self.assertNotIn("leftEyeOpen", face["metrics"])
                    self.assertNotIn("leftIrisX", face["metrics"])
                    self.assertIsNone(face["gaze"])
                    self.assertIn("lips", face["masks"])
                else:
                    self.assertNotIn("lips", face["masks"])
                    self.assertNotIn("mouth", face["masks"])
                    self.assertNotIn("lipHeight", face["metrics"])
                    self.assertNotIn("lipWidth", face["metrics"])
                    self.assertNotIn("mouthOpen", face["metrics"])

    def test_degenerate_eye_inside_face_cannot_hide_healthy_partner(self):
        """Discard a collapsed eye before checking for overlap with a supported eye."""
        points = landmarks()
        for index in RIGHT_EYE:
            points[index] = SimpleNamespace(x=.4, y=.4)
        face = _measure(points)
        self.assertIn("leftEye", face["masks"])
        self.assertIn("leftIris", face["masks"])
        self.assertNotIn("rightEye", face["masks"])
        self.assertNotIn("rightEyeOpen", face["metrics"])
        self.assertIn("right-eye-small", face["warnings"])
        self.assertIsNone(face["gaze"])

    def test_motion_uses_only_common_measurements(self):
        """A missing eye cannot imply a blink, while the observed face can move."""
        before = _measure(landmarks())
        points = landmarks(mouth_gap=21)
        points[159] = None
        for point in points:
            if point:
                point.x += .04
        after = _measure(points, {"yawDeg": 4, "pitchDeg": 0})
        delta = motion_delta(before, after)
        self.assertEqual(delta["mouthOpen"], .1)
        self.assertEqual(delta["faceCenterX"], .04)
        self.assertEqual(delta["yawDeg"], 4)
        self.assertEqual(delta["rightEyeOpen"], 0)
        self.assertNotIn("leftEyeOpen", delta)
        self.assertNotIn("gazeYawDeg", delta)
        self.assertEqual(motion_delta(None, after), {})
        self.assertEqual(motion_delta(before, None), {})
