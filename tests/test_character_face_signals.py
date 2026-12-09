"""Exercise aperture masks without requiring a recognized face or a model."""

from importlib.util import find_spec
from unittest import TestCase, skipUnless

VISION_AVAILABLE = find_spec("cv2") and find_spec("numpy")
if VISION_AVAILABLE:
    import cv2
    import numpy as np

    from voice_studio.vision.character_face_signals import FaceSignals

FEATURES = {"left_eye": [60 / 200, 55 / 160, .18, .15],
            "right_eye": [103 / 200, 55 / 160, .18, .15],
            "mouth": [77 / 200, 93 / 160, .24, .19]}
PARENT = [.20, .20, .58, .60]


def face_frame(eye_height, mouth_height, shift):
    """Draw a simple high-contrast face with changing apertures."""
    frame = np.full((160, 200, 3), 195, dtype=np.uint8)
    for x in (78, 121):
        cv2.ellipse(frame, (x + shift, 67), (11, eye_height), 0, 0, 360, (25, 25, 25), -1)
    cv2.ellipse(frame, (101 + shift, 108), (15, mouth_height), 0, 0, 360, (20, 20, 20), -1)
    return frame


@skipUnless(VISION_AVAILABLE, "optional Studio vision runtime")
class CharacterFaceSignalTests(TestCase):
    def test_measure_a_blink_and_lip_activity_on_a_moving_head(self):
        """Two eye closures yield one blink, while repeated mouth changes overlap the known cue."""
        signal = FaceSignals(PARENT, FEATURES, [[1000, 1500]])
        for index, (eye, mouth) in enumerate([(7, 1), (7, 8), (1, 8), (1, 1), (7, 9), (7, 1), (7, 1), (7, 1)]):
            shift = 2 * index
            subject = [PARENT[0] + shift / 200, *PARENT[1:]]
            signal.observe(1000 + index * 40, face_frame(eye, mouth, shift), subject)

        output = signal.result()
        self.assertIn({"kind": "blink-candidate", "region": "both_eyes", "startMs": 1080, "endMs": 1160},
                      output["events"])
        self.assertTrue(any(row["kind"] == "visible-speech-candidate" for row in output["events"]))
        self.assertEqual(len(output["regions"]["left_eye"]), 8)
        self.assertFalse(any(row["kind"] == "blink-candidate"
                             for row in signal.result([{"startMs": 1120, "endMs": 1160}])["events"]))

    def test_propose_feature_boxes_only_after_agreement_across_frames(self):
        """A head crop can suggest seed boxes, with separate status from observations."""
        signal = FaceSignals(PARENT, {}, [], PARENT)
        for index in range(5):
            shift = index * 2
            signal.observe(index * 120, face_frame(7, 8, shift), [PARENT[0] + shift / 200, *PARENT[1:]])
            if index == 1:
                self.assertEqual(signal.result()["featureCandidates"], {})
        output = signal.result()
        self.assertEqual(set(output["featureCandidates"]), {"left_eye", "right_eye", "mouth"})
        self.assertTrue(all(row["supportFrames"] == 5 for row in output["featureCandidates"].values()))
        self.assertFalse(output["regions"])
        self.assertFalse(output["events"])
