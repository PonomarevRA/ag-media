"""Catch incorrect identity extension at a cut, occlusion, or conflicting observation."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from voice_studio.app import media_pipeline
from voice_studio.vision.track_clarity_plan import KINDS, candidate_first_observations, text_observations, tracking_plan

HAS_VISION = find_spec("cv2") is not None and find_spec("numpy") is not None
if HAS_VISION:
    import cv2
    import numpy as np

    from voice_studio.vision.track_clarity_worker import backtrack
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
        self.assertEqual({r["kind"]: r["firstObservedMs"] for r in tracking_plan(report, 600)},
                         {"head": 160, "person": 250})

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
