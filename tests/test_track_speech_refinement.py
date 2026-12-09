"""Verify that earlier speaker observations stay tied to measured local A/V evidence."""

from copy import deepcopy
from importlib.util import find_spec
from unittest import TestCase, skipUnless

from voice_studio.graph.media_graph_model import build_graph, early_visible_speech
from voice_studio.vision.track_speech_refinement import speech_checks


def evidence_fixture():
    """Return an earlier run followed by a measured active face in a single cue."""
    box = [.2, .3, .18, .2]
    face = [7, *box, 1, 9]
    head = {"kind": "head", "track": "7:9", "visibleFromMs": 0, "firstObservedMs": 160,
            "measuredSupportMs": [160, 240], "basis": "optical-flow-verified",
            "samples": [{"timeMs": at, "endMs": at + 40, "box": box} for at in range(0, 160, 40)]}
    report = {"segments": [{"startMs": 0, "endMs": 800, "visualFace": 9}],
              "videoEvidence": {"timeline": {"stepMs": 40, "frames": [[] for _ in range(4)] + [[face] for _ in range(16)]}}}
    return report, [head]


class EarlierSpeechTest(TestCase):
    def test_clock_and_measured_context(self):
        """Keep earlier samples separate from the later context on the source clock."""
        report, tracks = evidence_fixture()
        original = deepcopy(report)
        row, = speech_checks(report, tracks)
        self.assertEqual((row["track"], row["faceId"], row["startMs"], row["joinMs"], row["endMs"]),
                         (7, 9, 0, 160, 800))
        self.assertEqual(len(row["boxes"]), 20)
        self.assertEqual(report, original)

    def test_rejects_cut_gap_silent_join_and_conflicting_activity(self):
        """An earlier face alone cannot provide a reliable link to a cue."""
        for problem in ("cut", "gap", "estimated", "silent", "competing", "overlap", "other-face", "crossing-cue"):
            with self.subTest(problem=problem):
                report, tracks = evidence_fixture()
                timeline = report["videoEvidence"]["timeline"]
                cue = report["segments"][0]
                if problem == "cut":
                    report["shotColors"] = [{"startMs": 120}]
                elif problem == "gap":
                    tracks[0]["samples"].pop()
                elif problem == "estimated":
                    timeline["estimatedFrames"] = [4]
                elif problem == "silent":
                    timeline["frames"][4][0][5] = 0
                elif problem == "competing":
                    timeline["frames"][2].append([8, .5, .3, .18, .2, 1, 10])
                elif problem == "overlap":
                    cue["overlaps"] = [{"startMs": 0, "endMs": 80}]
                elif problem == "other-face":
                    cue["visualFace"] = 10
                else:
                    report["segments"].append({"startMs": 400, "endMs": 800})
                self.assertEqual(speech_checks(report, tracks), [])

    def test_graph_retains_only_verified_early_interval(self):
        """Preserve source time and face ownership without creating speaker labels."""
        report, tracks = evidence_fixture()
        tracks[0]["earlySpeech"] = {"startMs": 40, "endMs": 160, "activeFrames": 3, "cueStartMs": 0,
                                    "basis": "light-asd-early-recheck"}
        report["trackRefinement"] = {"tracks": tracks}
        self.assertEqual(early_visible_speech(report, 800)[0][0]["faceId"], 9)
        graph = build_graph(report, kind="video", duration_ms=800)
        utterance, = (row for row in graph["nodes"] if row["kind"] == "utterance")
        self.assertEqual(utterance["data"]["earlyVisibleSpeech"][0]["startMs"], 40)
        self.assertFalse(any(edge[1] == "spoken_by" for edge in graph["edges"]))
        tracks[0]["earlySpeech"]["endMs"] = 200
        self.assertEqual(early_visible_speech(report, 800), {})

    @skipUnless(find_spec("cv2") and find_spec("numpy"), "optional Studio vision runtime")
    def test_worker_requires_a_consecutive_positive_suffix(self):
        """Isolated positives and scores from the later context cannot fill an early gap."""
        import numpy as np
        from voice_studio.workers.track_speech_worker import confirmed_suffix

        tail = [1.] * 8
        self.assertEqual(confirmed_suffix(np.array([-.1, .3, .9, .7, *tail]), 4), 3)
        self.assertEqual(confirmed_suffix(np.array([1., 1., 1., -.1, *tail]), 4), 0)
        self.assertEqual(confirmed_suffix(np.array([1., 1., 1., 1., -.1, *tail]), 4), 0)
