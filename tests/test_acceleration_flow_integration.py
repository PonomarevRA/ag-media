"""Cross-model acceptance cases for scheduling, observation and safe fallback."""
from array import array
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock

from voice_studio import flow_native, flow_timeline
from voice_studio.flow_ort import DirectSession


class FlowIntegration(unittest.TestCase):
    """Check that instrumentation never changes a result or double-counts concurrent work."""

    def test_recovery_delays_speaker_scoring_but_does_not_gate_scene(self):
        """Track the optional speech retry without imposing a dependency on early scene analysis."""
        graph = flow_timeline._DAG
        self.assertIn("whisper", graph["whisper-recovery"])
        self.assertIn("whisper-recovery", graph["dialogue-pauses"])
        self.assertIn("whisper-recovery", graph["light-asd"])
        self.assertNotIn("whisper-recovery", graph["scene"])

    def test_overlap_cost(self):
        """Two simultaneous names for a single geometry job cannot double its wall time."""
        measured = flow_timeline.rank([("asr", 0, 10), ("faces", 6, 12),
                                       ("geometry", 12, 20), ("geometry", 12, 20)])
        stages = {r["stage"]: r for r in measured}
        self.assertEqual(stages["asr"]["solo_ms"], 6)
        self.assertEqual(stages["faces"]["solo_ms"], 2)
        self.assertEqual(stages["geometry"]["elapsed_ms"], 8)
        self.assertEqual(sum(r["share_ms"] for r in measured), 20)

    def test_no_media_in_measurements(self):
        """Only names and times are exported, leaving every original progress value intact."""
        sent = []
        message = dict(stage="scene", state="done", elapsedMs=1, text="hidden content")

        @flow_timeline.profile_upload
        def upload(*, emit):
            """Send a fake result through the same instrumentation as the upload API."""
            emit(message)
            return message

        with patch.dict(os.environ, {"AG_MEDIA_PILOT":"1"}), patch.object(flow_timeline.policy, "event") as log:
            self.assertIs(upload(emit=sent.append), message)
            self.assertEqual(sent, [message])
            log.assert_called_once()
            self.assertNotIn("hidden content", str(log.call_args))

    def test_backoff_for_unique_frames(self):
        """Stop copying detector inputs after a miss streak, then probe again."""
        worker = flow_native.NativeCalls(None, "yunet.onnx", "opencv")
        operation = Mock(return_value=[1])
        for number in range(60):
            worker.call(array("i", [number]), operation)
            if number >= 11:
                self.assertEqual(worker.bytes, 0)
        for _ in range(2):
            self.assertEqual(worker.call(array("i", [99]), operation), [1])
        self.assertEqual(operation.call_count, 61)

    def test_unavailable_runtime(self):
        """An invalid profile cannot change the worker's input contract or output."""
        original = Mock()
        original.run.return_value = ["reference"]
        with patch("voice_studio.flow_ort.local_runner", side_effect=ValueError("broken")):
            session = DirectSession(SimpleNamespace(name="fixture"), original)
        self.assertIs(session.get_inputs(), original.get_inputs.return_value)
        self.assertEqual(session.run(None, {}), ["reference"])

    def test_speech_reservation(self):
        """An eight-thread winner for solo ASR needs a separate six-thread qualification."""
        from voice_studio.speech import recognition
        from voice_studio.vision.early_activity import CURRENT
        from voice_studio import flow_whisper
        state = CURRENT.set({"workers": [None]*3})
        try:
            with patch.dict(os.environ, {"AG_MEDIA_PILOT":"1"}), \
                 patch.object(recognition.MANAGER, "plan", return_value=SimpleNamespace(threads=14)), \
                 patch.object(flow_whisper, "candidate", side_effect=[("cpu",8), ("cpu",6)]) as choose:
                value = recognition._hindi_threads([1], "hi", flow_whisper.WORD_MODE, recognition.MODEL, 4, None, 600)
                self.assertEqual(value, 6)
                self.assertEqual(choose.call_args.kwargs["max_threads"], 6)
        finally:
            CURRENT.reset(state)
