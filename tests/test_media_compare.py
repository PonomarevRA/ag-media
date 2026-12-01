"""Cover the batch, visual difference and two-camera alignment contracts."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from voice_studio.mcp.screen_mcp import analyze_screenshot_batch, changed_observations


class ScreenBatchTests(TestCase):
    def test_batch_preserves_order_after_invalid_file(self):
        """Each item keeps its own report or error while the next file is still processed."""
        with patch("voice_studio.mcp.screen_mcp.analyze_screenshot",
                   side_effect=[{"ocr": []}, ValueError("invalid"), {"qrCodes": []}]) as analyze:
            items = analyze_screenshot_batch(["a", "bad", "b"], "en", "overview", "test")["items"]
        self.assertEqual([row["path"] for row in items], ["a", "bad", "b"])
        self.assertEqual([row["status"] for row in items], ["ok", "failed", "ok"])
        self.assertEqual(analyze.call_count, 3)

    def test_comparison_preserves_unmatched_occurrences(self):
        """Identical labels cancel in pairs while changes retain original geometry."""
        before = [{"text": "old", "box": [0, 0, 1, .5]}, {"text": "old", "box": [0, .5, 1, .5]}]
        after = [before[0], {"text": "new", "box": [0, .5, 1, .5]}]
        self.assertEqual(changed_observations(before, after), {"removed": [before[1]], "added": [after[1]]})


@skipUnless(find_spec("cv2") is not None and find_spec("numpy") is not None, "Vision runtime required")
class MediaComparisonTests(TestCase):
    def test_changed_boxes_and_dimension_mismatch(self):
        """Measure a known colored patch and decline pixel subtraction across different image sizes."""
        import cv2
        import numpy as np
        from voice_studio.vision.screen_diff import compare_pixels

        with TemporaryDirectory() as folder:
            reference, candidate = (Path(folder) / name for name in ("before.png", "after.png"))
            scene = np.zeros((100, 200, 3), dtype=np.uint8)
            self.assertTrue(cv2.imwrite(str(reference), scene))
            scene[20:40, 40:80] = 128
            self.assertTrue(cv2.imwrite(str(candidate), scene))
            result = compare_pixels(reference, candidate)
            self.assertEqual(result["changedFraction"], .04)
            self.assertEqual(result["regions"], [{"box": [.2, .2, .2, .2]}])
            self.assertTrue(cv2.imwrite(str(candidate), scene[:90]))
            self.assertEqual(compare_pixels(reference, candidate)["status"], "different-dimensions")

    def test_audio_lag_in_both_directions_and_no_false_shift_for_silence(self):
        """Distinct audio recovers either signed lag even after a gain change."""
        import numpy as np
        from voice_studio.vision.video_sync import align_audio

        rate = 1000
        reference = np.random.default_rng(874).normal(size=10 * rate)
        candidate = np.concatenate((np.zeros(1250), .3 * reference[:-1250]))
        for a, b, expected in ((reference, candidate, 1250), (candidate, reference, -1250)):
            result = align_audio(a, b, 3, sample_rate=rate)
            self.assertEqual(result["status"], "estimated")
            self.assertEqual(result["lagMs"], expected)
        self.assertEqual(align_audio(reference, np.zeros_like(reference), 3, sample_rate=rate)["status"], "no-match")
        tone = np.sin(2 * np.pi * 60 * np.arange(10 * rate) / rate)
        self.assertEqual(align_audio(tone, tone, 3, sample_rate=rate)["status"], "ambiguous")
