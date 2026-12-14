"""Test request-local speech and face budgets without decoding any private input."""
from concurrent.futures import Future
import os
import unittest
from unittest.mock import patch

from voice_studio import flow_schedule as scheduler, flow_whisper
from voice_studio.model_manager import Plan
from voice_studio.speech import recognition
from voice_studio.vision.early_activity import CURRENT


class SpeechPolicyTests(unittest.TestCase):
    """Keep the profiled Hindi path reversible under concurrent video work."""

    def setUp(self):
        """Use an eligible host and three independent face tasks."""
        self.enterContext(patch.dict(os.environ, {"AG_MEDIA_PILOT": "1"}, clear=True))
        self.plan = Plan(14, 49152, 9000, 4, True, True)
        self.activity = {"tasks": [Future() for _ in range(3)], "speech_width": 2}
        token = CURRENT.set(self.activity)
        self.addCleanup(CURRENT.reset, token)

    def test_reserve_and_release(self):
        """Under load use the baseline four threads. When a lane finishes, restore the approved six."""
        args = ([1], "hi", flow_whisper.WORD_MODE, recognition.MODEL, 4, None, 600)
        with patch.object(recognition.MANAGER, "plan", return_value=self.plan), \
                patch.object(flow_whisper, "candidate", side_effect=[("cpu", 6), None, ("cpu", 6)]) as choose:
            self.assertIsNone(recognition._hindi_threads(*args))
            self.assertEqual(choose.call_args.kwargs["max_threads"], 4)
            self.activity["tasks"][0].set_result(None)
            self.assertEqual(recognition._hindi_threads(*args), 6)

    def test_detector_cap_only_applies_to_preload(self):
        """Respect smaller manual limits and release the extra reservation after speech."""
        self.assertEqual(scheduler.shared_speech_width(self.plan, 3), 2)
        with patch.dict(os.environ, VOICE_YUNET_WORKERS="1"):
            self.assertEqual(scheduler.shared_speech_width(self.plan, 3), 1)
        with patch.dict(os.environ, AG_MEDIA_PREPARE_WIDTH="1"):
            self.assertEqual(scheduler.face_workers(self.plan, 3, 3, preparing=True), 1)
            self.assertEqual(scheduler.face_workers(self.plan, 3, 3, preparing=False), 3)

    def test_disabled_and_legacy(self):
        """Preserve the old per-lane policy for unshared decoding or opt-outs."""
        for key in ("AG_MEDIA_PILOT", "AG_MEDIA_FLOW_SCHEDULE", "AG_MEDIA_ASR_BUDGET"):
            with patch.dict(os.environ, {key: "0"}):
                self.assertIsNone(scheduler.shared_speech_width(self.plan, 3))
        self.assertEqual(scheduler.whisper_capacity(14, {"workers": [None] * 3}), 6)
