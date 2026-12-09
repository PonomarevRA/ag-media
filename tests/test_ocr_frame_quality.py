"""Protect bounded OCR frame ranking, source clocks and readable stroke measurements."""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


@unittest.skipUnless(find_spec("cv2") and find_spec("numpy"), "optional Studio vision runtime")
class OCRFrameQualityTests(unittest.TestCase):
    def test_sharp_text_wins_on_light_and_dark_backgrounds(self):
        """Clipped white backgrounds do not invalidate otherwise clear lettering."""
        import cv2
        import numpy as np

        from voice_studio.vision.ocr_frame_quality import measure_ocr_frame

        for background, foreground in ((245, 28), (28, 245)):
            with self.subTest(background=background):
                image = np.full((48, 260), background, np.uint8)
                cv2.putText(image, "Natural Dye Workshops", (9, 34), cv2.FONT_HERSHEY_SIMPLEX, .59,
                            foreground, 1, cv2.LINE_AA)
                sharp = measure_ocr_frame(image)
                blurry = measure_ocr_frame(cv2.GaussianBlur(image, (9, 9), 2.2))
                blank = measure_ocr_frame(np.full_like(image, background))
                self.assertGreater(sharp["score"], blurry["score"] + .2)
                self.assertGreater(sharp["score"], blank["score"] + .2)
                self.assertEqual(blank["strokeSupport"], 0.)
                self.assertIsNone(blank["glyphHeightPx"])
                scaled = measure_ocr_frame(image, np.float32(24))
                json.dumps(scaled, allow_nan=False)
                self.assertAlmostEqual(scaled["glyphHeightPx"],
                                       sharp["glyphHeightPx"] / 2, delta=.1)

    def test_screen_rank_keeps_legacy_primary_and_laptop_pass_budget(self):
        """Quality may choose clearer timestamps, but preserves lookup and OCR budgets."""
        import numpy as np

        from voice_studio.vision.screen_perspective_ocr import DisplayFrame, retry_display_ocr

        def measured(stamp, shot, path, item):
            """Supply already qualified displays independent of native model availability."""
            return DisplayFrame(stamp, shot, item["label"], np.zeros((96, 192, 3), np.uint8), np.eye(3),
                                (192, 96), [[0, 0], [1, 0], [1, 1], [0, 1]], {"score": item["quality"]})

        proposals = ((1000, "laptop", .90, .20), (1220, "tv", .87, .30),
                     (1280, "laptop", .84, .80), (1510, "tv", .78, .94))
        candidates = [(time, 2, Path("source.png"), {"label": label, "score": score, "quality": quality})
                      for time, label, score, quality in proposals]
        module = "voice_studio.vision.screen_perspective_ocr"
        with (TemporaryDirectory() as temp,
              patch(f"{module}.measure_display", side_effect=measured),
              patch(f"{module}.recognize", return_value=({}, {"tesseract": "ok"})) as ocr):
            baseline = retry_display_ocr(Path(temp), candidates, {}, selection_mode="legacy")
            quality = retry_display_ocr(Path(temp), candidates, {}, selection_mode="quality")
        self.assertEqual([row["timeMs"] for row in baseline["samples"]], [1000, 1220])
        self.assertEqual([row["timeMs"] for row in quality["samples"]], [1280, 1510])
        self.assertEqual(baseline["checks"], quality["checks"])
        self.assertEqual(baseline["ocrCrops"], quality["ocrCrops"])
        self.assertEqual([len(call.args[0]) for call in ocr.call_args_list], [1, 2, 1, 2])
        self.assertEqual({row["timeMs"] for row in baseline["considered"]},
                         {row["timeMs"] for row in quality["considered"]})

    def test_text_votes_keep_anchor_and_time_separation_on_both_sides(self):
        """An adjacent duplicate crop or alternate on the wrong side cannot buy an extra vote."""
        from voice_studio.vision.track_clarity_worker import select_text_crops

        rows = {stamp: (stamp, None, stamp) for stamp in (110, 145, 170, 225, 300, 370, 420)}
        scores = {110: .25, 145: .95, 170: .7, 225: .2, 300: .5, 370: .3, 420: .8}
        baseline = [rows[key] for key in (110, 170, 300, 370)]
        with patch("voice_studio.vision.track_clarity_worker.measure_text_box",
                   side_effect=lambda _, stamp: {"score": scores[stamp]}):
            a, _ = select_text_crops(baseline, list(rows.values()), 300, "legacy")
            b, evidence = select_text_crops(baseline, list(rows.values()), 300, "quality")
        self.assertEqual([row[0] for row in a], [110, 170, 300, 370])
        self.assertEqual([row[0] for row in b], [145, 225, 300, 420])
        self.assertEqual(evidence["timeMs"], 145)
        self.assertEqual(evidence["candidateCount"], 7)
