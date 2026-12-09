"""Check agreement rules for optional visual attributes."""

from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from voice_studio.speech.speaker_profiles import fill_appearance
from voice_studio.vision.face_appearance import (
    apparent_age_and_sex,
    describe_appearance,
    merge_appearance_windows,
    shift_appearance_times,
)


class FaceAppearanceTests(TestCase):
    def test_class_age_and_hair_are_present_only_for_repeatable_samples(self):
        first = {"face": 3, "timeMs": 100, "age": 23, "appearanceClass": "female",
                 "appearanceScore": .96, "hairRgb": [30, 20, 18]}
        next_sample = {**first, "timeMs": 400, "age": 27, "hairRgb": [32, 22, 20]}
        incomplete = describe_appearance([first], {})[3]
        self.assertNotIn("age", incomplete)
        self.assertNotIn("appearanceClass", incomplete)
        self.assertEqual(incomplete["ageEvidence"]["status"], "insufficient")
        record = describe_appearance([first, next_sample], {})[3]
        self.assertEqual((record["age"], record["appearanceClass"], record["hairSwatch"]), (25, "female", "#1f1513"))
        self.assertEqual(record["ageRange"], [23, 27])
        self.assertEqual(record["appearanceEvidence"]["sampleTimesMs"], [100, 400])
        conflicting = {**next_sample, "appearanceClass": "male", "age": 40, "hairRgb": [120, 110, 100]}
        record = describe_appearance([first, conflicting], {})[3]
        self.assertEqual(record["ageEvidence"]["status"], "conflicting")
        self.assertEqual(record["appearanceEvidence"]["status"], "conflicting")
        self.assertNotIn("appearanceClass", record)
        self.assertNotIn("hairSwatch", record)

    def test_extra_frames_fill_age_only_when_a_unique_majority_agrees(self):
        def samples(*ages):
            return [{"face": 3, "timeMs": index * 160, "age": age}
                    for index, age in enumerate(ages)]

        result = describe_appearance(samples(24, 42, 27, 25), {}, allow_age_consensus=True)
        self.assertEqual((result[3]["age"], result[3]["ageSamples"]), (25, 3))
        self.assertEqual(result[3]["ageEvidence"]["sampleTimesMs"], [0, 320, 480])
        for ambiguous in (samples(22, 42), samples(20, 29, 38), samples(20, 25, 41, 43)):
            result = describe_appearance(ambiguous, {}, allow_age_consensus=True)[3]
            self.assertNotIn("age", result)
            self.assertEqual(result["ageEvidence"]["status"], "conflicting")

    def test_a_burst_and_an_unrelated_hair_frame_do_not_establish_age_or_class(self):
        """Closely spaced timestamps carry only one independent vote per trait."""
        first = {"face": 3, "timeMs": 80, "age": 24, "appearanceClass": "male", "appearanceScore": .95}
        later = {**first, "timeMs": 120, "appearanceQuality": 9}
        distant = {"face": 3, "timeMs": 440, "hairRgb": [30, 20, 18]}
        result = describe_appearance([first, later, distant], {})[3]
        for key in ("ageEvidence", "appearanceEvidence"):
            self.assertEqual(result[key], {"status": "insufficient", "sampleTimesMs": [120]})

    def test_class_uses_repeated_moderate_evidence_but_rejects_contradictions(self):
        """Agreement across three separated frames can support a moderate model score."""
        samples = [{"face": 3, "timeMs": index * 160, "appearanceClass": "male", "appearanceScore": score}
                   for index, score in enumerate((.83, .84, .85))]
        result = describe_appearance(samples, {})[3]
        self.assertEqual(result["appearanceClass"], "male")
        self.assertEqual(result["appearanceEvidence"]["modelScore"], .84)
        samples.append({"face": 3, "timeMs": 800, "appearanceClass": "female", "appearanceScore": .78})
        result = describe_appearance(samples, {})[3]
        self.assertNotIn("appearanceClass", result)
        self.assertEqual(result["appearanceEvidence"]["status"], "conflicting")

    def test_offset_and_conflicting_windows_carry_witnesses_into_the_same_video_clock(self):
        """A fresh conflicting window cannot be overwritten by a previous public estimate."""
        first = {"age": 29, "ageSamples": 2, "ageRange": [27, 31], "sampleTimesMs": [160, 480],
                 "ageEvidence": {"status": "estimated", "sampleTimesMs": [160, 480]}}
        second = {"age": 44, "ageSamples": 2, "ageRange": [42, 45],
                  "ageEvidence": {"status": "estimated", "sampleTimesMs": [80, 320]}}
        shifted = shift_appearance_times(second, 1000)
        self.assertEqual(shifted["ageEvidence"]["sampleTimesMs"], [1080, 1320])
        self.assertEqual(second["ageEvidence"]["sampleTimesMs"], [80, 320])
        facts = merge_appearance_windows(first, shifted)
        self.assertNotIn("age", facts)
        self.assertEqual(facts["ageEvidence"], {"status": "conflicting", "sampleTimesMs": [160, 480, 1080, 1320]})
        self.assertNotIn("age", fill_appearance(facts, [first]))
        self.assertEqual(fill_appearance({}, [first])["ageRange"], [27, 31])

    def test_model_requires_a_usable_crop_and_named_valid_output(self):
        """Skip unusable crops without invoking the optional native model."""
        try:
            import cv2
            import numpy as np
        except ImportError:
            self.skipTest("Optional OpenCV runtime is unavailable")

        def infer(blob):
            """Expose named outputs using the same data and axes as OpenVINO."""
            self.assertEqual(blob.shape, (1, 3, 62, 62))
            return {"fc3_a": np.array([.28]), "prob": np.array([.12, .88])}

        blank = np.full((62, 62, 3), 115, dtype=np.uint8)
        self.assertEqual(apparent_age_and_sex(self.fail, blank), {})
        squares = (np.indices((62, 62)) // 4).sum(axis=0) % 2 * 150 + 45
        image = cv2.cvtColor(squares.astype(np.uint8), cv2.COLOR_GRAY2BGR)
        result = apparent_age_and_sex(infer, image)
        self.assertAlmostEqual(result["age"], 28)
        self.assertEqual(result["appearanceClass"], "male")
        invalid = apparent_age_and_sex(lambda _: {"fc3_a": np.array([.28]), "prob": np.array([np.nan, .88])},
                                      image)
        self.assertIn("age", invalid)
        self.assertNotIn("appearanceClass", invalid)
        scores = {"prob": np.array([.12, .88])}
        for outputs in (scores, {**scores, "fc3_a": np.array([np.nan])}):
            result = apparent_age_and_sex(lambda _: outputs, image)
            self.assertEqual(result["appearanceClass"], "male")
            self.assertNotIn("age", result)
        self.assertEqual(apparent_age_and_sex(lambda _: {**scores, "fc3_a": np.array([.16])}, image), {})

    def test_additional_samples_do_not_enter_clothing_matching(self):
        from voice_studio.vision.clothing_review import sample_requests

        track = [(index, (50, 30, 90, 85)) for index in range(30)]
        requests, _ = sample_requests([track], {1: 1}, 640, 360, appearance_faces=[1])
        self.assertEqual({at for at, rows in requests.items() if rows == [(1, 1)]}, {10, 20})
        self.assertEqual({at for at, rows in requests.items() if rows == [(1, 1, "appearance")]}, {5, 25})

    def test_appearance_samples_seek_larger_in_frame_faces_near_separated_anchors(self):
        """Retain wardrobe sampling and use credible crop anchors for apparent age/class."""
        from voice_studio.vision.clothing_review import sample_requests

        track = [(index, (50, 30, 90, 85)) for index in range(30)]
        track[5] = (5, (50, 30, 45, 45))
        track[7] = (7, (-5, 30, 120, 120))
        track[26] = (26, (50, 30, 100, 100))
        requests, _ = sample_requests([track], {1: 1}, 640, 360, appearance_faces=[1])
        self.assertEqual({at for at, rows in requests.items() if rows == [(1, 1, "appearance")]}, {4, 26})

    def test_clothing_model_absence_does_not_disable_the_optional_age_class_model(self):
        """Profiles continue on silent visible faces when only the appearance model is ready."""
        from voice_studio.vision.clothing_review import review_clothing

        rows = [{"face": 1, "timeMs": 160, "age": 23}, {"face": 1, "timeMs": 320, "age": 25}]
        track = [(index, (50, 30, 90, 85)) for index in range(30)]
        with patch("voice_studio.vision.clothing_review.mediapipe_interpreter", return_value=("python", "vision")), patch(
            "voice_studio.vision.clothing_review.model_resource",
            side_effect=lambda capability, *_: Path(__file__) if capability == "vision.appearance" else None,
        ), patch("voice_studio.vision.clothing_review.collect_samples", return_value=rows) as collect:
            aliases, clothing, report = review_clothing(None, [track], {}, {1: 1}, 640, 360)
        self.assertEqual((aliases, clothing), ({1: 1}, {}))
        self.assertEqual(report["appearance"][1]["age"], 24)
        self.assertEqual(collect.call_args.args[5], [1])
