"""Protect retries on mixed, failed, regional and small OCR inputs in the pilot."""

import os
from unittest import TestCase
from unittest.mock import patch

from voice_studio.vision.ocr_fallback import pilot_profile
from voice_studio.vision import recognition_ocr_retry as retry


class PilotRetryTests(TestCase):
    """Keep the legacy path by default and scope the experiment to confirmed blanks."""

    def test_only_clean_pp_document_batches(self):
        """Partial failure or any other provider must keep the rescue pass."""
        complete = {"pp-ocrv5": "ok"}
        with patch.dict(os.environ, AC13_RETRY="roi"):
            self.assertEqual("roi", retry.select_retry_policy(complete, 11))
            for mode in (7, 13):
                self.assertEqual("all", retry.select_retry_policy(complete, mode))
            for stages in ({"apple-vision": "partial", **complete}, {"pp-ocrv5": "partial"},
                           {"apple-vision": "ok"}, {"tesseract": "ok"}, {}):
                self.assertEqual("all", retry.select_retry_policy(stages, 11))

    def test_rescue_region_and_error_slots_without_moving_results(self):
        """Preserve ordering and original reads when a neighboring region needs correction."""
        full = (0, "img", (0, 0, 1, 1), 1280, 720)
        small = (1, "img", (0, 0, 1, 1), 1280, 719)
        crop = (2, "img", (0, 0, 1, .75), 1920, 810)
        jobs = [full, small, crop, full, full]
        line = [{"text": "data", "score": .9}]
        results = [[], [], [], None, line]
        with patch.object(retry, "prepared_ocr_job", side_effect=lambda job, *_: job) as prepare:
            def corrected(selected):
                """Return a distinct read for each slot to verify the in-place association."""
                self.assertEqual([small, crop, full], selected)
                return [[{"text": str(job[0]), "score": .9}] for job in selected], {}

            actual = retry.retry_empty_ocr(jobs, results, corrected, None, policy="roi")
            self.assertEqual(3, prepare.call_count)
        self.assertEqual([], actual[0])
        self.assertEqual(["1", "2", "0"], [item[0]["text"] for item in actual[1:4]])
        self.assertIs(line, actual[4])
        self.assertTrue(retry.retry_candidate(full, [], "all"))

    def test_isolate_outputs_only_when_configured(self):
        """Do not invalidate the prior cache when no pilot controls are enabled."""
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual("", pilot_profile())
            self.assertEqual("all", retry.select_retry_policy({"pp-ocrv5": "ok"}, 11))
            profiles = set()
            for key in ("AC13_DET_MAX", "AC13_RETRY", "AC13_BUFFERS", "AC13_REC_BATCH"):
                with patch.dict(os.environ, {key: "1"}):
                    profiles.add(pilot_profile())
            self.assertEqual(4, len(profiles))
