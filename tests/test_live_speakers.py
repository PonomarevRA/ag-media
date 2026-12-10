"""Check streaming speaker attribution, bounded references and recoverable uncertainty."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from voice_studio.speech import live_speakers


class LiveSpeakerTests(unittest.TestCase):
    """Use controlled orthogonal acoustic vectors independent of the native model runtime."""

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.wav = Path(directory.name) / "window.wav"
        self.wav.write_bytes(b"fixed fixture")
        self.session = "73" * 16
        self.words = [{"startMs": 200, "endMs": 2000, "text": "Hello"}]
        self.turns = [{"startMs": 100, "endMs": 2400, "speaker": 1}]

    def label(self, labels, stamp=0, source="system", floor=0):
        return labels.label(self.wav, self.words, self.turns, 2500, stamp, self.session, source, floor)

    def test_recurring_speaker_and_retry_keep_the_same_label(self):
        """Chunk-local IDs are replaced with source-local gallery IDs."""
        labels = live_speakers.LiveSpeakerLabels()
        vectors = [{1: [[1.0, 0.0]]}, {1: [[0.0, 1.0]]}, {1: [[1.0, 0.0]]}, {1: [[1.0, 0.0]]}]
        with (patch.object(live_speakers, "local_encoder_id", return_value="unit test"),
              patch.object(live_speakers, "extract_embeddings", side_effect=vectors) as extract):
            first, _ = self.label(labels)
            next_one, _ = self.label(labels, 4000, floor=1)
            recalled, _ = self.label(labels, 8000, floor=2)
            retry, _ = self.label(labels, 8000, floor=2)
            mic, _ = self.label(labels, source="microphone")
        self.assertEqual([first[0]["speaker"], next_one[0]["speaker"], recalled[0]["speaker"], mic[0]["speaker"]],
                         [1, 2, 1, 1])
        self.assertEqual(retry, recalled)
        self.assertEqual(recalled[0]["startMs"], 8200)
        self.assertEqual(extract.call_count, 4)

    def test_overlap_learns_only_exclusive_speech_and_keeps_ambiguous_cues(self):
        """Mixed voices must not become acoustic references or receive a single identity."""
        turns = [{"startMs": 0, "endMs": 2200, "speaker": 1}, {"startMs": 1800, "endMs": 4000, "speaker": 2}]
        self.assertEqual(live_speakers.clean_spans(turns, 4000), {1: [[0, 1800]], 2: [[2200, 4000]]})
        words = [{"startMs": 1800, "endMs": 2100, "text": "Both"}]
        with (patch.object(live_speakers, "local_encoder_id", return_value="unit test"),
              patch.object(live_speakers, "extract_embeddings", return_value={1: [[1, 0]], 2: [[0, 1]]})):
            result, warning = live_speakers.LiveSpeakerLabels().label(
                self.wav, words, turns, 4000, 1000, self.session, "microphone", 0
            )
        self.assertIsNone(warning)
        self.assertEqual(result, [{"startMs": 2800, "endMs": 3100, "text": "Both", "speaker": None, "overlap": True}])

    def test_missing_private_history_does_not_reassign_a_saved_label(self):
        """After a restart, use fresh numbers without pretending to know earlier voices."""
        with (patch.object(live_speakers, "local_encoder_id", return_value="unit test"),
              patch.object(live_speakers, "extract_embeddings", return_value={1: [[1, 0]]})):
            rows, _ = self.label(live_speakers.LiveSpeakerLabels(), stamp=12000, floor=2)
        self.assertEqual(rows[0]["speaker"], 3)

    def test_embedding_failure_preserves_the_transcript(self):
        """An optional diarization dependency failure never loses recognized text."""
        with patch.object(live_speakers, "local_encoder_id", side_effect=FileNotFoundError):
            rows, warning = self.label(live_speakers.LiveSpeakerLabels(), 3000)
        self.assertEqual(rows[0]["text"], "Hello")
        self.assertIsNone(rows[0]["speaker"])
        self.assertEqual(warning, live_speakers.VOICE_WARNING)


if __name__ == "__main__":
    unittest.main()
