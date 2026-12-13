"""Check explicit ASR selection through the real file and video speech dispatcher."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch
import wave

from voice_studio.mod_runtime import execution_scope
from voice_studio.speech import media_transcript as media
from voice_studio.speech.gigaam import GIGAAM_ID


class ASRProviderTests(TestCase):
    def test_selected_model_owns_language_detection_and_transcript_without_whisper(self):
        """Keep custom provider metadata even when Russian ASR is also available."""
        root = Path(self.enterContext(TemporaryDirectory()))
        wav = root / "input.wav"
        with wave.open(str(wav), "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            stream.writeframes(b"\x00\x00" * 16000)
        snapshot = Mock()
        snapshot.selected.return_value = "example.asr"
        snapshot.selected_model.return_value = "multilingual-v1"
        snapshot.provenance.return_value = [{"modId": "example.asr", "origin": "user"}]
        self.enterContext(execution_scope(snapshot))
        self.enterContext(patch.object(media, "ready", return_value=False))
        russian = self.enterContext(patch.object(media, "russian_provider", return_value=GIGAAM_ID))
        detector = self.enterContext(patch.object(media, "detect_whisper_language"))
        for language in ("ru", "auto", "en"):
            with self.subTest(language=language):
                detected = "ru" if language == "auto" else language
                snapshot.invoke.return_value = [{
                    "result": {"language": detected},
                    "transcription": [{"text": "Test", "offsets": {"from": 60, "to": 500}}],
                }]
                result = media.transcribe_wav(wav, root, language, quality=True)
                self.assertEqual(snapshot.invoke.call_args.args[1]["language"], language)
                self.assertEqual(result["language"], detected)
                self.assertEqual(result["recognitionProvider"], "example.asr")
                self.assertEqual(result["recognitionModel"], "multilingual-v1")
                self.assertNotIn("recognitionWarning", result)
        russian.assert_not_called()
        detector.assert_not_called()
        self.assertEqual(snapshot.invoke.call_count, 3)
