"""Check target agreement, original sample ownership, cuts and candidate ambiguity."""

from copy import deepcopy
from unittest import TestCase

from voice_studio.graph.media_graph_ingest import append_person_layer
from voice_studio.graph.media_graph_model import MediaGraph, person_observations
from voice_studio.vision.gaze_targets import attach_gaze_targets


def fixture():
    """Two gaze witnesses point right from face 4 toward face 8."""
    gaze = {"origin": [.2, .4], "screenVector": [.42, 0], "basis": "head-and-irises", "confidence": .9}
    frames = [{"timeMs": stamp, "people": [{"track": 3, "faceId": 4, "gaze": gaze}]}
              for stamp in (0, 250)]
    face = [3, .16, .35, .08, .1, 0, 4]
    target = [6, .55, .35, .08, .1, 0, 8]
    return {"durationMs": 500, "videoEvidence": {
        "personLayer": {"frames": frames, "sampleWidth": 640, "sampleHeight": 480},
        "timeline": {"stepMs": 40, "frames": [[face, target] for _ in range(13)]},
        "editorTimeline": {"shots": [{"startMs": 0}]},
    }}


class GazeTargetTests(TestCase):
    def test_two_measured_samples_link_to_a_distinct_target(self):
        report = fixture()
        original = report["videoEvidence"]["personLayer"]
        self.assertTrue(attach_gaze_targets(report))
        for row, witness in zip(report["videoEvidence"]["personLayer"]["frames"], (0, 240)):
            target = row["people"][0]["gazeTarget"]
            self.assertEqual((target["kind"], target["faceId"], target["supportTimesMs"]), ("person", 8, [0, 250]))
            self.assertEqual(target["sampleTimeMs"], witness)
        self.assertNotIn("gazeTarget", original["frames"][0]["people"][0])
        graph = MediaGraph(500, "en")
        person_observations(graph, report)
        measured = graph.nodes["person_observation:250:3"]["data"]
        self.assertEqual(measured["gaze"]["screenVector"], [.42, 0])
        self.assertEqual(measured["gazeTarget"]["supportTimesMs"], [0, 250])

    def test_a_single_face_cell_cannot_confirm_two_gaze_samples(self):
        report = fixture()
        frames = report["videoEvidence"]["personLayer"]["frames"]
        frames[1]["timeMs"] = 38
        self.assertFalse(attach_gaze_targets(report))
        frames[0]["timeMs"] = 245
        frames[1]["timeMs"] = 400
        report["sceneEvidence"] = {"shotStartsMs": [0, 244]}
        self.assertFalse(attach_gaze_targets(report))

    def test_near_tie_cut_gap_and_frontal_gaze_leave_target_unknown(self):
        for reason in ("tie", "cut", "occlusion", "frontal"):
            with self.subTest(reason=reason):
                report = fixture()
                evidence = report["videoEvidence"]
                if reason == "tie":
                    for frame in evidence["timeline"]["frames"]:
                        frame.append([9, .72, .35, .08, .1, 0, 10])
                if reason == "cut":
                    report["sceneEvidence"] = {"shotStartsMs": [0, 200]}
                if reason == "occlusion":
                    evidence["timeline"]["frames"][2] = []
                if reason == "frontal":
                    evidence["personLayer"]["frames"][0]["people"][0]["gaze"]["screenVector"] = [.03, 0]
                original = deepcopy(report)
                self.assertFalse(attach_gaze_targets(report))
                self.assertEqual(report, original)

    def test_objects_require_local_measured_boxes(self):
        report = fixture()
        for frame in report["videoEvidence"]["timeline"]["frames"]:
            frame.pop()
        box = [.55, .35, .08, .1]
        report["objectTimeline"] = [{"id": "object:cup", "label": "cup", "boxSamples": [[1000, box, .9]]}]
        self.assertFalse(attach_gaze_targets(report))
        report["objectTimeline"][0]["boxSamples"] = [[0, box, .9]]
        self.assertFalse(attach_gaze_targets(report))
        report["objectTimeline"][0]["boxSamples"] = [[0, box, .9], [250, box, .9]]
        self.assertTrue(attach_gaze_targets(report))
        target = report["videoEvidence"]["personLayer"]["frames"][1]["people"][0]["gazeTarget"]
        self.assertEqual((target["objectTrackId"], target["sampleTimeMs"]), ("object:cup", 250))
        report["objectTimeline"] = []
        self.assertTrue(attach_gaze_targets(report))
        self.assertNotIn("gazeTarget", report["videoEvidence"]["personLayer"]["frames"][1]["people"][0])

    def test_window_offsets_person_ids_and_measurement_clock(self):
        layer = fixture()["videoEvidence"]["personLayer"]
        merged = {}
        append_person_layer(merged, layer, 120_000, 120_500, 1_000_000)
        row = merged["personLayer"]["frames"][1]
        self.assertEqual(row["timeMs"], 120_250)
        self.assertEqual((row["people"][0]["track"], row["people"][0]["faceId"]), (1_000_003, 1_000_004))
        self.assertEqual(row["sampleWidth"], 640)
