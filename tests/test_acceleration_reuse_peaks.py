"""Verify the opt-in frame selector down to primary OCR dispatch."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from voice_studio.core.optional_runtime import runtime_ready
from voice_studio.vision.scene.clock import read_frame_clock
from voice_studio.vision.scene.peaks import augment_peaks
from voice_studio.vision.video_scene import MAX_OCR_REGIONS, ocr_jobs, primary_jobs


class PeakTests(unittest.TestCase):
    """Protect one-frame text bursts, native shot boundaries and baseline OCR slots."""

    def make_plan(self, cuts=()):
        """Model a short flash between two samples during the usual OCR cooldown."""
        frames = [(i, i * 33) for i in range(12)]
        plan = [dict(sourceFrame=i, timeMs=frames[i][1]) for i in (0, 10)]
        scores = [0.] * len(frames)
        scores[3:5] = [.07, .08]
        augment_peaks(plan, frames, set(cuts), scores)
        return plan

    def test_clock_scores(self):
        """Read change scores from the existing log without touching the native clock."""
        log = "frame:0 pts:0 pts_time:0\nlavfi.scene_score=0\nframe:1 pts:1 pts_time:0.033\nlavfi.scene_score=0.052\n"
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            (folder / "frames.log").write_text(log)
            frames, cuts, scores = read_frame_clock(folder, include_scores=True)
            self.assertEqual(read_frame_clock(folder), (frames, cuts))
            self.assertEqual(scores, [0., .052])

    def test_cuts(self):
        """Reject a peak coinciding with the final editorial cut and its immediate neighbors."""
        for cuts in ([3], [2], [4]):
            self.assertEqual(len(self.make_plan(cuts)), 2)

    @unittest.skipUnless(runtime_ready("vision"), "Requires Studio vision runtime")
    def test_short_flash(self):
        """Read the entire flash even after a recent anchor or with a face in the shot."""
        import sys
        from voice_studio.core.optional_runtime import runtime_path
        with patch.object(sys, "path", [str(runtime_path("vision")), *sys.path]):
            import numpy as np
            from voice_studio.vision.scene_ocr import FULL
            peak = self.make_plan()[1]
            self.assertEqual(peak["sourceFrame"], 3)
            history = {(0, FULL): (0, None)}
            for faces in ([], [[0, 0, .3, .4]]):
                jobs = ocr_jobs(np.zeros((12, 24, 3), np.uint8), Path("3.jpg"),
                                dict(peak, faces=faces), history)
                self.assertEqual(jobs, [(99, Path("3.jpg"), FULL, 24, 12)])
                self.assertEqual(history, {(0, FULL): (0, None)})

    def test_full_budget(self):
        """Leave anchors unchanged even if the primary OCR budget is full."""
        jobs = [(i + 200,) for i in range(MAX_OCR_REGIONS)]
        plan = self.make_plan()
        self.assertEqual(primary_jobs([(99,), *jobs], plan), jobs)
        self.assertEqual(primary_jobs([(99,), *jobs[:-1]], plan), [(99,), *jobs[:-1]])
