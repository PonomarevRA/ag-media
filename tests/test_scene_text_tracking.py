"""Validate bounded text follow-up plans and source-clock evidence."""

import unittest

from voice_studio.graph.media_graph_ingest import text_track_window
from voice_studio.vision.scene_text_tracking import MAX_RECHECKS, MAX_WINDOWS, followup_windows, recheck_candidates, shot_ends


class SceneTextTrackingTests(unittest.TestCase):
    def test_windows_end_at_measured_cut_without_joining_shots(self):
        """A cut separates adjacent text readings, even when their native windows overlap."""
        clock = [(0, 0, 0), (0, 800, 20), (1, 900, 22), (1, 1000, 24)]
        self.assertEqual(shot_ends(clock), {0: 900})
        windows = followup_windows({800: 0, 1020: 1, 1200: 1}, shot_ends(clock))
        self.assertEqual(windows, [{"startMs": 800, "endMs": 900, "shot": 0},
                                   {"startMs": 1020, "endMs": 2780, "shot": 1}])

    def test_decode_budget_keeps_first_and_last_sampled_shots(self):
        """The longest source cannot force an unbounded number of separate native seeks."""
        anchors = {position * 5000: position for position in range(30)}
        windows = followup_windows(anchors, {})
        self.assertEqual(len(windows), MAX_WINDOWS)
        self.assertEqual((windows[0]["shot"], windows[-1]["shot"]), (0, 29))

    def test_source_relative_merge_keeps_uncertain_end(self):
        """Window-local OCR and appearance times shift without inventing an end."""
        result = text_track_window({
            "status": "ok",
            "tracks": [{"readingMs": 60, "lastVisibleMs": 170, "lastReadingMs": 60, "endMs": None,
                        "patchLostByMs": 200, "observations": [{"timeMs": 170}]}],
            "verification": [{"readingMs": 60, "timeMs": 200, "confirmed": False}],
        }, 2000, 2600)
        self.assertEqual(result["tracks"][0], {
            "readingMs": 2060, "lastVisibleMs": 2170, "lastReadingMs": 2060, "endMs": None,
            "patchLostByMs": 2200, "observations": [{"timeMs": 2170}],
        })
        self.assertEqual(result["verification"][0]["readingMs"], 2060)
        self.assertEqual(result["verification"][0]["timeMs"], 2200)

    def test_rechecks_keep_late_coverage_and_share_identical_crops(self):
        """Early crowded frames cannot consume the entire retry budget."""
        stamps = list(range(100, 1300, 100))
        samples = {stamp: (0, "image.png") for stamp in stamps}
        tracks = [{"endReason": "appearance-lost", "verificationDueMs": stamp,
                   "observations": [{"box": [0.1, 0.1, 0.3, 0.15]}]} for stamp in stamps]
        candidates = recheck_candidates(samples, [*tracks, tracks[0]])
        self.assertEqual(len(candidates), MAX_RECHECKS)
        self.assertEqual(candidates[0][0][0], 100)
        self.assertEqual(candidates[-1][0][0], 1200)
        self.assertEqual(len(candidates[0][1]), 2)


if __name__ == "__main__":
    unittest.main()
