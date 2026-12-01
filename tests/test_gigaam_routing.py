"""Exercise Russian routing through the Studio's ordinary timed transcript path."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import wave

from voice_studio.speech import media_transcript
from voice_studio.speech.gigaam import GIGAAM_ID, GIGAAM_MODEL


class GigaAMRoutingTests(TestCase):
    def setUp(self):
        """Create a canonical PCM fixture and one timed word from either decoder."""
        folder = self.enterContext(TemporaryDirectory())
        self.root = Path(folder)
        self.wav = self.root / "input.wav"
        with wave.open(str(self.wav), "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            stream.writeframes(b"\x00\x00" * 16000)
        self.raw = [{"text": "Дорога.", "offsets": {"from": 60, "to": 500},
                     "words": [{"text": "Дорога.", "offsets": {"from": 60, "to": 500}}]}]
        self.snapshot = self.enterContext(patch.object(media_transcript, "current_snapshot")).return_value
        self.provider = self.enterContext(patch.object(media_transcript, "russian_provider", return_value=GIGAAM_ID))
        self.detect = self.enterContext(patch.object(media_transcript, "detect_whisper_language", return_value="ru"))
        self.whisper = self.enterContext(patch.object(media_transcript, "recognize_file", return_value=self.raw))
        self.snapshot.invoke_mod.return_value = [{"transcription": self.raw}]

    def call(self, language):
        """Run the same stage used by file and video analysis."""
        return media_transcript.transcribe_wav(self.wav, self.root, language, audio_start_ms=200)

    def test_explicit_russian_skips_language_detector(self):
        """Route explicit Russian and shift word and phrase offsets onto the video clock."""
        result = self.call("ru")
        self.detect.assert_not_called()
        self.whisper.assert_not_called()
        self.assertEqual(result["recognitionModel"], GIGAAM_MODEL)
        self.assertEqual(result["segments"][0]["words"][0]["startMs"], 260)

    def test_auto_russian_uses_both_engines_in_order(self):
        """Use Whisper only for language detection on confidently Russian input."""
        result = self.call("auto")
        self.detect.assert_called_once()
        self.snapshot.invoke_mod.assert_called_once()
        self.whisper.assert_not_called()
        self.assertEqual((result["language"], result["languageMode"]), ("ru", "auto"))

    def test_auto_english_stays_on_whisper(self):
        """Preserve Whisper for detections outside the Russian route."""
        self.detect.return_value = "en"
        result = self.call("auto")
        self.snapshot.invoke_mod.assert_not_called()
        self.assertEqual(self.whisper.call_args.args[2], "en")
        self.assertEqual(result["language"], "en")

    def test_empty_gigaam_response_falls_back(self):
        """Keep a working transcript and fallback details when GigaAM returns no cues."""
        self.snapshot.invoke_mod.return_value = [{"transcription": []}]
        result = self.call("auto")
        self.whisper.assert_called_once()
        self.assertEqual(result["recognitionFallback"]["from"], GIGAAM_ID)
        self.assertEqual(result["segments"][0]["text"], "Дорога.")
