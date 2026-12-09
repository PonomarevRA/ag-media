"""Cover the source clock and shot boundary of seeded character tracking."""

from importlib.util import find_spec
from unittest import TestCase, skipUnless

VISION_AVAILABLE = find_spec("cv2") and find_spec("numpy")
if VISION_AVAILABLE:
    import numpy as np

    from voice_studio.vision.character_profile_features import compare_regions, describe_regions
    from voice_studio.vision.character_reidentification import (
        _select_candidate, accepts_appearance_match, search_character_frames,
    )
    from voice_studio.vision.character_tracking import track_character_frames


WIDTH = 240
HEIGHT = 180
CHARACTER_WIDTH = 54
CHARACTER_HEIGHT = 48


def character_frame(x, y):
    """Draw a moving, asymmetrically textured shape on a stationary background."""
    frame = np.full((HEIGHT, WIDTH, 3), (46, 60, 82), dtype=np.uint8)
    character = frame[y:y + CHARACTER_HEIGHT, x:x + CHARACTER_WIDTH]
    character[12:45, 8:46] = (24, 146, 227)
    character[1:17, 9:19] = (42, 166, 238)
    character[5:17, 34:42] = (29, 153, 232)
    character[20:27, 14:20] = (40, 44, 53)
    character[20:26, 31:38] = (41, 43, 54)
    character[29:35, 10:16] = (31, 38, 209)
    character[33:36, 23:30] = (40, 44, 53)
    character[37:43, 37:43] = (88, 76, 116)
    return frame


@skipUnless(VISION_AVAILABLE, "optional Studio vision runtime")
class CharacterTrackingTests(TestCase):
    def test_source_profile_uses_two_independent_details_to_resolve_nearby_lookalikes(self):
        """An eye and a separate mark resolve a whole-box appearance tie."""
        seed = character_frame(57, 63)
        rival = character_frame(145, 63)
        for offset_x, offset_y in ((9, 14), (29, 29)):
            y = 63 + offset_y
            left = seed[y:y + 14, 57 + offset_x:71 + offset_x]
            right = rival[y:y + 14, 145 + offset_x:159 + offset_x]
            left[:] = right[:] = (35, 153, 231)
            left[:, 6:8] = 60
            right[6:8, :] = 60
        pair = seed.copy()
        pair[:, 145:199] = rival[:, 145:199]
        box = [57 / WIDTH, 63 / HEIGHT, CHARACTER_WIDTH / WIDTH, CHARACTER_HEIGHT / HEIGHT]
        eye = [66 / WIDTH, 77 / HEIGHT, 14 / WIDTH, 14 / HEIGHT]
        mark = [86 / WIDTH, 92 / HEIGHT, 14 / WIDTH, 14 / HEIGHT]
        views = [(0, seed, box)]
        frames = [(500, pair), (1000, pair.copy())]

        single = search_character_frames(frames, views, [], step_ms=500, positive_labels=[{"left_eye": eye}])
        self.assertEqual(single["scan"]["ambiguousFrames"], 2)
        result = search_character_frames(frames, views, [], step_ms=500,
                                         positive_labels=[{"left_eye": eye, "mark": mark}])
        self.assertEqual(result["scan"]["automaticFrames"], 2)
        self.assertEqual(result["samples"][-1]["featureEvidence"]["supportingRegions"], ["left_eye", "mark"])
        self.assertAlmostEqual(result["samples"][-1]["box"][0], 57 / WIDTH, delta=.02)
        self.assertTrue(result["visualFeatures"]["references"][0]["palette"])

    def test_small_features_and_skin_or_beard_color_alone_cannot_promote_a_match(self):
        """A missing eye at small scale and two patches from one color group stay weak evidence."""
        image = character_frame(57, 63)
        box = [57 / WIDTH, 63 / HEIGHT, CHARACTER_WIDTH / WIDTH, CHARACTER_HEIGHT / HEIGHT]
        labels = {"skin": [69 / WIDTH, 75 / HEIGHT, 12 / WIDTH, 12 / HEIGHT],
                  "beard": [90 / WIDTH, 93 / HEIGHT, 12 / WIDTH, 12 / HEIGHT],
                  "left_eye": [73 / WIDTH, 81 / HEIGHT, 4 / WIDTH, 4 / HEIGHT]}
        parts, observed = describe_regions(image, box, labels)
        bonus, evidence = compare_regions(image, box, parts)
        self.assertEqual(observed["left_eye"]["status"], "too-small")
        self.assertEqual(evidence["scores"], {"skin": 1., "beard": 1.})
        self.assertEqual(bonus, 0.)

    def test_detail_bonus_does_not_replace_a_whole_box_with_a_nested_crop(self):
        """Agreement on a local detail cannot shrink a single unambiguous subject box."""
        whole = {"box": [.2, .1, .6, .8]}
        crop = {"box": [.24, .14, .5, .7]}
        self.assertEqual(_select_candidate([(.91, .91, whole), (.89, .97, crop)]), (whole, "candidate"))

    def test_source_profile_requires_stronger_evidence_for_large_scale_changes(self):
        """Small parts and enlarged background patches cannot use the normal-scale threshold."""
        self.assertTrue(accepts_appearance_match(.77, .82, .74, 100, 81))
        self.assertFalse(accepts_appearance_match(.77, .82, .74, 100, 25))
        self.assertFalse(accepts_appearance_match(.77, .82, .74, 25, 100))
        self.assertTrue(accepts_appearance_match(.85, .88, .66, 25, 100))

    def test_source_profile_requires_palette_agreement_for_borderline_matches(self):
        """A similarly shaped low-score crop needs a compatible color distribution."""
        self.assertFalse(accepts_appearance_match(.76, .80, .66, 100, 100))
        self.assertTrue(accepts_appearance_match(.74, .72, .74, 100, 100))
        self.assertTrue(accepts_appearance_match(.83, .88, .68, 100, 100))

    def test_source_profile_reconnects_after_long_gap_and_keeps_distractor_out(self):
        """The same identity can return elsewhere after a long stretch with a lookalike."""
        box = [57 / WIDTH, 63 / HEIGHT, CHARACTER_WIDTH / WIDTH, CHARACTER_HEIGHT / HEIGHT]
        seed = character_frame(57, 63)
        lookalike = seed.copy()
        patch = lookalike[63:111, 57:111]
        patch[16:38, 12:44] = patch[16:38, 12:44][::-1, ::-1]
        before = character_frame(57, 63)
        after = character_frame(132, 83)
        after[0:40] = (215, 173, 40)
        frames = [(0, before), (500, before.copy()), (1000, lookalike), (1500, lookalike.copy()),
                  (80_000, after), (80_500, after.copy())]
        report = search_character_frames(frames, [(0, seed, box)], [(1000, lookalike, box)], step_ms=500)
        self.assertEqual([(row["firstFrameMs"], row["lastFrameMs"]) for row in report["sightings"]],
                         [(0, 500), (80_000, 80_500)])
        self.assertGreaterEqual(report["scan"]["distractorFrames"], 2)
        self.assertAlmostEqual(report["samples"][-1]["box"][0], 132 / WIDTH, delta=.03)

    def test_source_profile_does_not_promote_a_single_or_ambiguous_frame(self):
        """Duplicate locations and isolated matches do not extend an anchored profile."""
        seed = character_frame(57, 63)
        box = [57 / WIDTH, 63 / HEIGHT, CHARACTER_WIDTH / WIDTH, CHARACTER_HEIGHT / HEIGHT]
        doubled = seed.copy()
        doubled[63:111, 145:199] = doubled[63:111, 57:111]
        blank = np.full_like(seed, seed[0, 0])
        frames = [(500, blank), (1000, seed), (1500, blank), (2000, doubled), (2500, doubled.copy())]
        report = search_character_frames(frames, [(0, seed, box)], [], step_ms=500)
        self.assertEqual(report["samples"], [{"timeMs": 0, "box": box, "basis": "anchor"}])
        self.assertEqual(report["scan"]["ambiguousFrames"], 2)
        self.assertEqual(report["scan"]["unconfirmedFrames"], 1)

    def test_source_profile_requires_support_on_each_side_of_cut(self):
        """Matching positions separated by a hard cut are independent evidence."""
        seed = character_frame(57, 63)
        box = [57 / WIDTH, 63 / HEIGHT, CHARACTER_WIDTH / WIDTH, CHARACTER_HEIGHT / HEIGHT]
        first = np.full_like(seed, (0, 0, 90))
        second = np.full_like(seed, (240, 0, 0))
        for frame in (first, second):
            frame[63:111, 57:111] = seed[63:111, 57:111]
        views = [(0, seed, box)]
        single_per_shot = [(1000, first), (1500, second)]
        result = search_character_frames(single_per_shot, views, [], step_ms=500)
        self.assertEqual(result["sightings"], [])
        self.assertEqual(result["scan"]["unconfirmedFrames"], 2)
        two_per_shot = [(1000, first), (1500, first.copy()), (2000, second), (2500, second.copy())]
        result = search_character_frames(two_per_shot, views, [], step_ms=500)
        self.assertEqual([(row["firstFrameMs"], row["lastFrameMs"]) for row in result["sightings"]],
                         [(1000, 1500), (2000, 2500)])

    def test_source_profiles_with_reciprocal_views_remain_separate(self):
        """Both profiles keep their subject when together and abstain when only the other remains."""
        first = character_frame(57, 63)
        second = character_frame(145, 63)
        patch = second[63:111, 145:199]
        patch[16:38, 12:44] = patch[16:38, 12:44][::-1, ::-1]
        together = first.copy()
        together[63:111, 145:199] = patch
        left = [57 / WIDTH, 63 / HEIGHT, CHARACTER_WIDTH / WIDTH, CHARACTER_HEIGHT / HEIGHT]
        right = [145 / WIDTH, 63 / HEIGHT, CHARACTER_WIDTH / WIDTH, CHARACTER_HEIGHT / HEIGHT]
        left_view, right_view = (0, first, left), (0, second, right)
        frames = [(500, together), (1000, together.copy()), (1500, first), (2000, first.copy()),
                  (2500, second), (3000, second.copy())]
        for target, other, expected in (
            (left_view, right_view, [500, 1000, 1500, 2000]),
            (right_view, left_view, [500, 1000, 2500, 3000]),
        ):
            result = search_character_frames(frames, [target], [other], step_ms=500)
            automatic = [row for row in result["samples"] if row["basis"] == "profile-reidentified"]
            self.assertEqual([row["timeMs"] for row in automatic], expected)
            self.assertEqual(result["scan"]["distractorFrames"], 2)
            for row in automatic:
                self.assertAlmostEqual(row["box"][0], target[2][0], delta=.03)

    def test_seed_keeps_same_track_when_an_animated_shape_moves_and_holds(self):
        """Report measured times and follow the same shape through a held animation frame."""
        samples = [(1250, 57, 63), (1290, 61, 64), (1367, 61, 64), (1453, 64, 66), (1517, 69, 68)]
        box = [57 / WIDTH, 63 / HEIGHT, CHARACTER_WIDTH / WIDTH, CHARACTER_HEIGHT / HEIGHT]
        report = track_character_frames(((time, character_frame(x, y)) for time, x, y in samples), box)

        self.assertEqual(report["status"], "tracked")
        self.assertIsNone(report["stopMs"])
        self.assertEqual([row["timeMs"] for row in report["samples"]], [sample[0] for sample in samples])
        self.assertEqual(report["samples"][0]["basis"], "anchor")
        self.assertTrue(all(row["basis"] == "tracked" for row in report["samples"][1:]))
        for row, (_, x, y) in zip(report["samples"], samples):
            self.assertAlmostEqual(row["box"][0], x / WIDTH, delta=.025)
            self.assertAlmostEqual(row["box"][1], y / HEIGHT, delta=.025)

    def test_cut_does_not_attach_to_the_same_shape_in_a_new_shot(self):
        """Stop at a strong plan change even when the new plan contains the same shape."""
        before_cut = character_frame(61, 64)
        after_cut = np.full_like(before_cut, (215, 173, 40))
        after_cut[64:112, 61:115] = before_cut[64:112, 61:115]
        frames = [(500, character_frame(57, 63)), (550, before_cut), (600, after_cut), (700, after_cut)]
        box = [57 / WIDTH, 63 / HEIGHT, CHARACTER_WIDTH / WIDTH, CHARACTER_HEIGHT / HEIGHT]
        report = track_character_frames(iter(frames), box)

        self.assertEqual(report["status"], "cut")
        self.assertEqual(report["stopMs"], 600)
        self.assertEqual([row["timeMs"] for row in report["samples"]], [500, 550])

    def test_uniform_anchor_does_not_start_a_track(self):
        """A uniformly colored patch does not provide evidence of a character."""
        frame = np.full((HEIGHT, WIDTH, 3), 112, dtype=np.uint8)
        report = track_character_frames(iter([(2000, frame), (2067, frame)]), [.2, .2, .25, .25])

        self.assertEqual(report["status"], "no-texture")
        self.assertFalse(any(row["basis"] == "tracked" for row in report["samples"]))

    def test_cut_detects_a_color_change_at_the_same_luminance(self):
        """Stop when the background cuts between colors with identical grayscale."""
        subject = character_frame(61, 64)[64:112, 61:115]
        blue = np.full((HEIGHT, WIDTH, 3), (240, 0, 0), dtype=np.uint8)
        red = np.full_like(blue, (0, 0, 90))
        blue[64:112, 61:115] = subject
        red[64:112, 61:115] = subject
        box = [61 / WIDTH, 64 / HEIGHT, CHARACTER_WIDTH / WIDTH, CHARACTER_HEIGHT / HEIGHT]
        report = track_character_frames(iter([(500, blue), (550, red)]), box)

        self.assertEqual(report["status"], "cut")
        self.assertEqual(report["stopMs"], 550)
        self.assertEqual([row["timeMs"] for row in report["samples"]], [500])

    def test_replacement_on_the_same_background_does_not_inherit_the_track(self):
        """Reject a similar silhouette with a distinct palette on the same set."""
        first = character_frame(57, 63)
        before_replacement = character_frame(61, 64)
        replacement = before_replacement.copy()
        patch = replacement[64:112, 61:115]
        silhouette = (patch != replacement[0, 0]).any(axis=2)
        patch[silhouette] = patch[silhouette][:, [2, 1, 0]]
        box = [57 / WIDTH, 63 / HEIGHT, CHARACTER_WIDTH / WIDTH, CHARACTER_HEIGHT / HEIGHT]
        frames = [(500, first), (550, before_replacement), (600, replacement), (700, replacement)]
        report = track_character_frames(iter(frames), box)

        self.assertEqual(report["status"], "lost")
        self.assertEqual(report["stopMs"], 600)
        self.assertEqual([row["timeMs"] for row in report["samples"]], [500, 550])

    def test_short_occlusion_keeps_a_gap_and_recovers_the_original(self):
        """A one-frame obstruction should not terminate the original track or draw a fake box."""
        hidden = np.full((HEIGHT, WIDTH, 3), (46, 60, 82), dtype=np.uint8)
        frames = [(500, character_frame(57, 63)), (540, character_frame(60, 63)),
                  (580, hidden), (620, character_frame(65, 63)), (660, character_frame(67, 63))]
        box = [57 / WIDTH, 63 / HEIGHT, CHARACTER_WIDTH / WIDTH, CHARACTER_HEIGHT / HEIGHT]
        report = track_character_frames(iter(frames), box)

        self.assertEqual(report["status"], "tracked")
        self.assertEqual(report["gaps"], [{"startMs": 580, "endMs": 620}])
        self.assertEqual([row["timeMs"] for row in report["samples"]], [500, 540, 620, 660])
