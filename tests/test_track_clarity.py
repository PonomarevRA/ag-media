"""Catch incorrect identity extension at a cut, occlusion, or conflicting observation."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from voice_studio.app import media_pipeline
from voice_studio.vision.track_clarity_plan import (
    KINDS, candidate_first_observations, select_candidates, text_observations, tracking_plan,
)

HAS_VISION = find_spec("cv2") is not None and find_spec("numpy") is not None
if HAS_VISION:
    import cv2
    import numpy as np

    from voice_studio.vision.track_clarity_worker import backtrack, patch_signature, pixel_box, refine_box
    from voice_studio.vision.track_text_verification import verify_readings


@unittest.skipUnless(HAS_VISION, "optional Studio vision runtime")
class BacktrackWorkerTest(unittest.TestCase):
    def setUp(self):
        """Generate the same moving, textured tile at different amounts of blur."""
        rng = np.random.default_rng(12)
        tile = rng.integers(15, 235, (52, 74), dtype=np.uint8)
        self.frames = []
        for index in range(9):
            frame = np.full((200, 320), 110, dtype=np.uint8)
            x, y = 100 + 2 * index, 55
            appearance = cv2.GaussianBlur(tile, (5, 5), 1.6) if index < 4 else tile
            frame[y:y + 52, x:x + 74] = appearance
            self.frames.append((index * 40, frame))
        self.anchor = {"track": "track-1", "anchorMs": 320, "firstObservedMs": 320, "earliestMs": 0,
                       "shotStartMs": 0, "box": [116 / 320, 55 / 200, 74 / 320, 52 / 200],
                       "label": "Sample name", "competitors": []}

    def test_four_kinds_share_track_evidence_without_timing_rewrites(self):
        for kind in KINDS:
            with self.subTest(kind=kind):
                found = backtrack(self.frames, {**self.anchor, "kind": kind})
                self.assertIsNotNone(found)
                self.assertEqual(found["visibleFromMs"], 0)
                self.assertEqual(found["samples"][-1]["endMs"], 320)
                self.assertAlmostEqual(found["samples"][0]["box"][0], 100 / 320, delta=.013)
                self.assertEqual(found.get("readingMs"), 320 if kind == "text" else None)

    def test_rejects_occlusion_cut_and_conflicting_reading(self):
        opaque = np.full_like(self.frames[0][1], 244)
        frames = [(stamp, opaque if stamp < 200 else image) for stamp, image in self.frames]
        row = backtrack(frames, {**self.anchor, "kind": "object"})
        self.assertEqual(row["visibleFromMs"], 200)
        blocked = {**self.anchor, "kind": "text", "competitors": [(240, self.anchor["box"])]}
        self.assertIsNone(backtrack(self.frames, blocked))
        self.assertIsNone(backtrack(self.frames, {**self.anchor, "kind": "head", "earliestMs": 280}))

    def test_head_backtracks_from_sharper_frame_through_observed_box(self):
        """Use clear native pixels and publish only samples before the first measured frame."""
        box = self.anchor["box"]
        first = [106 / 320, *box[1:]]
        anchor = {**self.anchor, "kind": "head", "anchorMs": 120, "firstObservedMs": 120,
                  "box": first, "measuredBoxes": [[120, first], [320, box]]}
        found = backtrack(self.frames, anchor)
        self.assertIsNotNone(found)
        self.assertEqual((found["firstObservedMs"], found["anchorObservedMs"], found["anchorFrameMs"]),
                         (120, 320, 320))
        self.assertEqual(found["measuredSupportMs"], [120, 320])
        self.assertEqual(found["basis"], "optical-flow-verified")
        self.assertEqual(found["samples"][-1]["endMs"], 120)
        wrong_first = [.01, first[1], *first[2:]]
        self.assertIsNone(backtrack(self.frames, {**anchor, "measuredBoxes": [[120, wrong_first], [320, box]]}))
        self.assertIsNone(backtrack(self.frames, {**anchor, "measuredBoxes": [[120, first], [130, first]]}))

    def test_head_ranks_later_native_frames_by_crop_sharpness(self):
        """A blurred second detector frame is a witness, while a third sharp frame is the anchor."""
        box = self.anchor["box"]
        first = [104 / 320, *box[1:]]
        blurred = [106 / 320, *box[1:]]
        anchor = {**self.anchor, "kind": "head", "anchorMs": 80, "firstObservedMs": 80,
                  "box": first, "measuredBoxes": [[80, first], [120, blurred], [320, box]]}
        found = backtrack(self.frames, anchor)
        self.assertIsNotNone(found)
        self.assertEqual(found["anchorObservedMs"], 320)
        self.assertEqual(found["measuredSupportMs"], [80, 120, 320])

    def test_person_confirms_clear_body_box_at_fresh_detector_times(self):
        """Reuse the same physical verification for two fresh body detections."""
        first = [108 / 320, *self.anchor["box"][1:]]
        anchor = {**self.anchor, "kind": "person", "firstObservedMs": 160,
                  "measuredBoxes": [[160, first], [320, self.anchor["box"]]]}
        found = backtrack(self.frames, anchor)
        self.assertIsNotNone(found)
        self.assertEqual(found["measuredSupportMs"], [160, 320])
        self.assertEqual(found["samples"][-1]["endMs"], 160)

    def test_head_flow_can_ignore_independent_jaw_motion(self):
        """Fit the upper face when a changing lower face breaks the whole-box fit."""
        random = np.random.default_rng(5)
        texture = cv2.GaussianBlur(random.integers(15, 235, (90, 100), dtype=np.uint8), (3, 3), .8)
        current = np.full((210, 320), 115, dtype=np.uint8)
        earlier = current.copy()
        current[50:140, 110:210] = texture
        texture[45:] = np.roll(texture[45:], 4, axis=1)
        earlier[50:140, 108:208] = texture
        box = [110 / 320, 50 / 210, 100 / 320, 90 / 210]
        reference = patch_signature(current, pixel_box(box, current.shape))
        self.assertIsNone(refine_box(current, earlier, box, reference, "object"))
        result = refine_box(current, earlier, box, reference, "head")
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result[0][0], 108 / 320, delta=1 / 320)

    def test_ocr_requires_distinct_native_frames_and_keeps_the_confirmed_time(self):
        box = [.2, .3, .6, .4]
        def checked(stamp, text, where=box):
            return stamp, [{"text": text, "box": where}], box

        first = checked(100, "Studio audio")
        self.assertIsNone(verify_readings("STUDIO AUDIO", [first, checked(120, "STUDIO AUDIO")]))
        self.assertIsNone(verify_readings("STUDIO AUDIO", [first, checked(160, "STUDlO AUD10")]))
        self.assertIsNone(verify_readings("STUDIO AUDIO", [first, checked(160, "Studio audio", [.01,.01,.1,.1])]))
        proof = verify_readings("STUDIO AUDIO", [first, checked(170, "studio audio!")])
        self.assertEqual(proof["confirmedAtMs"], [100, 170])
        self.assertEqual(proof["readingMs"], 100)


class TrackClarityPlanTest(unittest.TestCase):
    def test_scroll_mosaic_does_not_supply_a_frame_reading(self):
        mosaic = {"box": [.2, .3, .3, .05], "text": "Combined scroll"}
        direct = {"box": [.2, .5, .3, .05], "text": "Direct reading"}
        frame = {"timeMs": 500, "text": [mosaic, direct],
                 "interfaces": [{"elements": [{**mosaic, "basis": "scroll-mosaic"}]}]}
        labels = [reading[3] for reading in text_observations({"sceneEvidence": {"frames": [frame]}})]
        self.assertEqual(labels, ["Direct reading"])

    def test_planner_keeps_better_late_ocr_and_never_passes_a_cut(self):
        box = [.15, .3, .22, .13]
        previous = [.6, .3, .22, .13]
        observations = [(260, "sample", previous, "Sample", .75),
                        (360, "sample", box, "Sample", .62), (440, "sample", box, "Sample", .91)]
        rows = list(candidate_first_observations(observations, [0, 280], "text"))
        row = next(row for row in rows if row["firstObservedMs"] == 360)
        self.assertEqual(row["anchorMs"], 440)
        self.assertEqual(row["earliestMs"], 280)

    def test_sparse_readings_of_one_title_do_not_create_multiple_starts(self):
        box = [.18, .42, .53, .11]
        observations = [(800, "studio", box, "Studio", .85), (1760, "studio", box, "Studio", .85)]
        rows = list(candidate_first_observations(observations, [0], "text"))
        self.assertEqual([row["firstObservedMs"] for row in rows], [800])

    def test_heads_and_people_require_stable_observations_and_known_geometry(self):
        face = [3, .1, .2, .2, .2, .9, 8]
        person = {"track": 3, "faceId": 8, "box": [.08, .14, .35, .6]}
        report = {"videoEvidence": {
            "timeline": {"stepMs": 40, "frames": [[], [], [], [face], [face], [face]], "estimatedFrames": [3]},
            "personLayer": {"frames": [{"timeMs": 250, "people": [person]}, {"timeMs": 500, "people": [person]}]},
        }}
        rows = {r["kind"]: r for r in tracking_plan(report, 600)}
        self.assertEqual({kind: row["firstObservedMs"] for kind, row in rows.items()}, {"head": 160, "person": 250})
        self.assertEqual([at for at, _ in rows["head"]["measuredBoxes"]], [160, 200])
        self.assertNotIn("measuredBoxes", rows["person"])

    def test_shifted_body_boxes_do_not_count_as_fresh_detections(self):
        """Do not turn a shifted box into an independent detector witness."""
        person = {"track": 3, "faceId": 8, "box": [.08, .14, .35, .6]}
        frames = [{"timeMs": at, "people": [{**person, "bodyBoxMeasured": measured}]}
                  for at, measured in ((250, True), (500, False), (750, True))]
        report = {"videoEvidence": {"personLayer": {"frames": frames}}}
        row = tracking_plan(report, 1000)[0]
        self.assertEqual([at for at, _ in row["measuredBoxes"]], [250, 750])
        self.assertEqual(tracking_plan(report, 700), [])
        frames[-1]["people"][0]["bodyBoxMeasured"] = False
        self.assertEqual(tracking_plan(report, 1000), [])

    def test_head_budget_reserves_room_for_unique_activity(self):
        """An active start enters the cap without discarding the general temporal sample."""
        candidates = [{"anchorMs": stamp, "activeAtFirstObservation": stamp == 50} for stamp in range(100)]
        planned = select_candidates(candidates, "head")
        self.assertEqual(len(planned), 12)
        self.assertEqual([planned[0]["anchorMs"], planned[-1]["anchorMs"]], [0, 99])
        self.assertTrue(any(row["anchorMs"] == 50 for row in planned))

    def test_only_unique_activity_on_the_first_measured_frame_gets_priority(self):
        """A second active face vetoes priority, including on the first observed frame."""
        face = [3, .1, .2, .2, .2, 1, 8]
        other = [5, .6, .2, .2, .2, 1, 9]
        frames = [[], [], [face], [face, other]]
        report = {"videoEvidence": {"timeline": {"stepMs": 40, "frames": frames}}}
        row = next(row for row in tracking_plan(report, 220) if row["track"] == "3:8")
        self.assertTrue(row["activeAtFirstObservation"])
        frames[2].append(other)
        row = next(row for row in tracking_plan(report, 220) if row["track"] == "3:8")
        self.assertNotIn("activeAtFirstObservation", row)

    def test_upload_retains_original_report_and_publishes_separate_layer(self):
        metadata = {"kind": "video", "durationMs": 600, "hasAudio": True}
        raw = {"segments": []}
        layer = {"status": "ok", "anchors": 1, "tracks": []}
        messages = []
        with (patch.object(media_pipeline, "probe_source", return_value=metadata),
              patch.object(media_pipeline, "transcribe_media", return_value=dict(raw)),
              patch("voice_studio.vision.track_clarity.refine_video_tracks", return_value=layer) as measure):
            report = media_pipeline.transcribe_uploaded_media(Path("/tmp"), "auto", Path("/tmp/source.mp4"),
                                                              backtrack=True,
                                                              publish=lambda name, data: messages.append((name, data)))
        self.assertEqual(report, {**raw, "trackRefinement": layer})
        self.assertEqual(messages, [("track-refinement", {"trackRefinement": layer})])
        self.assertEqual(measure.call_args.args[3]["segments"], [])
