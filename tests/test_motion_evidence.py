"""Check source-clock discontinuities and snapshot compatibility for motion evidence."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from voice_studio.graph.media_graph_model import build_graph
from voice_studio.graph.media_graph_store import MediaGraphStore, identify
from voice_studio.vision.motion_evidence import (
    MAX_WINDOWS, clean_motion_report, empty_motion, measure_motion, merge_motion_window,
    motion_sample_plan,
)


class MotionEvidenceTests(TestCase):
    def test_plan_samples_across_video_with_native_ordinals_and_cuts(self):
        frames = [(index, index * 40) for index in range(3000)]
        plan = motion_sample_plan(frames, {8, 10, 2998})
        self.assertEqual(len({row["window"] for row in plan}), MAX_WINDOWS)
        self.assertEqual(plan[0]["timeMs"], 0)
        self.assertGreater(plan[-1]["timeMs"], 118_900)
        self.assertEqual([row["shot"] for row in plan if row["sourceFrame"] in {8, 10}], [1, 2])
        self.assertEqual([row["sourceFrame"] for row in plan],
                         sorted({row["sourceFrame"] for row in plan}))

    def test_unreliable_and_cut_pairs_cannot_confirm_an_event(self):
        import numpy as np

        image = np.zeros((80, 96, 3), np.uint8)
        mask = np.zeros(image.shape[:2], np.uint8)
        mask[20:36, 20:38] = 255
        plan = [{"timeMs": index * 80, "shot": int(index >= 3), "window": 0} for index in range(6)]
        updates = iter([(mask, "measured", None), (None, "registration", None),
                        (mask, "measured", None), (mask, "measured", None)])
        motion = measure_motion(plan, lambda index: image.copy(), mask_pair=lambda *args: next(updates))
        self.assertEqual(motion["coverage"]["pairCount"], 4)
        self.assertEqual(motion["coverage"]["skippedPairs"], 1)
        self.assertEqual([(row["startMs"], row["endMs"], row["evidence"]) for row in motion["events"]],
                         [(80, 81, "candidate"), (320, 401, "confirmed")])

    def test_gaps_in_decode_break_report_coverage_and_association(self):
        import numpy as np

        image = np.zeros((80, 96, 3), np.uint8)
        plan = [{"timeMs": ms, "shot": 0, "window": 0} for ms in (0, 80, 160, 240, 320, 700, 780)]
        result = measure_motion(plan, lambda index: None if index == 2 else image)
        windows = result["coverage"]["windows"]
        self.assertEqual([(row["startMs"], row["endMs"], row["measuredPairCount"]) for row in windows],
                         [(0, 81, 1), (240, 321, 1), (700, 781, 1)])
        self.assertEqual(result["coverage"]["measuredPairCount"], 3)
        self.assertFalse(result["events"])

    def test_verified_camera_shift_projects_the_prior_box(self):
        import numpy as np

        image = np.zeros((90, 120, 3), np.uint8)
        first, second = (np.zeros(image.shape[:2], np.uint8) for _ in range(2))
        first[20:34, 15:29] = 255
        second[20:34, 37:51] = 255
        translation = np.float32([[1, 0, 22], [0, 1, 0]])
        plan = [{"timeMs": time, "shot": 0, "window": 0} for time in (0, 80, 160)]
        pairs = iter([(first, "measured", None), (second, "measured", translation)])
        result = measure_motion(plan, lambda index: image, mask_pair=lambda *args: next(pairs))
        self.assertEqual(len(result["events"]), 1)
        event = result["events"][0]
        self.assertEqual(event["evidence"], "confirmed")
        self.assertEqual(event["representativeMs"], 80)
        self.assertEqual(event["box"][0], 15 / 120)

    def test_graph_round_trip_paging_and_unavailable_layer(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.mp4"
            source.write_bytes(b"local source")
            media = {"kind": "video", "durationMs": 2000}
            store = MediaGraphStore(root / "snapshots")
            measured = empty_motion("ok")
            measured["coverage"].update(pairCount=6, measuredPairCount=4, skippedPairs=2,
                                        windows=[{"startMs": 0, "endMs": 800}])
            measured["events"] = [
                {"startMs": stamp, "endMs": stamp + 81, "representativeMs": stamp,
                 "sampleCount": 2, "box": [.2, .3, .15, .1], "changedPixels": 100}
                for stamp in (80, 320)
            ]
            graph = build_graph({"language": "en", "segments": [], "sceneEvidence": {
                "status": "ok", "motionEvidence": measured}}, **{"kind": "video", "duration_ms": 2000})
            key = store.publish(identify(source), media, graph, "en", {})["snapshotId"]
            first = store.motion_evidence(key, 0, 800, limit=1)
            second = store.motion_evidence(key, 0, 800, offset=first["nextOffset"], limit=1)
            self.assertEqual([first["items"][0]["startMs"], second["items"][0]["startMs"]], [80, 320])
            self.assertEqual(second["coverage"]["measuredPairCount"], 4)
            self.assertIsNone(second["nextOffset"])
            self.assertFalse(store.motion_evidence(key, 401, 500)["items"])
            old = store.publish(identify(source), media, {"nodes": [], "edges": []}, "en", {})["snapshotId"]
            self.assertEqual(store.motion_evidence(old, 0, None)["status"], "unavailable")

    def test_import_validation_and_window_rebasing(self):
        value = empty_motion("ok")
        value["coverage"].update(measuredPairCount=2, pairCount=2, windows=[{"startMs": 0, "endMs": 600}])
        value["events"] = [
            {"startMs": 60, "endMs": 200, "representativeMs": 120, "sampleCount": 2,
             "box": [.2, .1, .4, .2], "changedPixels": 40},
            {"startMs": 100, "endMs": 230, "representativeMs": 99, "sampleCount": 2,
             "box": [.1, .1, .2, .2]},
        ]
        clean = clean_motion_report(value, 500)
        self.assertEqual(len(clean["events"]), 1)
        target = empty_motion()
        merge_motion_window(target, clean, 1000, 1500)
        self.assertEqual(target["events"][0]["representativeMs"], 1120)
        window = target["coverage"]["windows"][0]
        self.assertEqual((window["startMs"], window["endMs"]), (1000, 1500))
