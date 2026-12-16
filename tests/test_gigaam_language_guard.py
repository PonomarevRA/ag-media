"""Exercise empty Russian recognition independently of model installation and CLI versions."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import wave

from voice_studio.speech import media_transcript as media
from voice_studio.speech.gigaam import GIGAAM_ID, GIGAAM_MODEL
from voice_studio.speech.recognition import _confident_language


class LanguageGuardTests(TestCase):
    """Use distinguishable PCM halves and a real timed utterance shape."""

    def setUp(self):
        """Create the same 16 kHz mono WAV the upload decoder sends to each model."""
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.wav = self.root / "source.wav"
        self.write_wav(6)
        self.cues = [{"text": "Тест", "offsets": {"from": 0, "to": 500}}]
        self.snapshot = self.enterContext(patch.object(media, "current_snapshot")).return_value
        self.snapshot.invoke_mod.return_value = [{"transcription": []}]
        self.enterContext(patch.object(media, "is_replacement", return_value=False))
        self.enterContext(patch.object(media, "temporary_directory", side_effect=TemporaryDirectory))
        self.provider = self.enterContext(patch.object(media, "russian_provider", return_value=GIGAAM_ID))
        self.detect = self.enterContext(patch.object(media, "detect_whisper_language"))
        self.whisper = self.enterContext(patch.object(media, "recognize_file", return_value=self.cues))

    def write_wav(self, seconds):
        """Use different constant samples at opposite ends to detect overlapping reads."""
        with wave.open(str(self.wav), "wb") as out:
            out.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            for value in (1, 2):
                out.writeframes(bytes((value, 0)) * (16000 * seconds))

    def run_clip(self, language="ru", **options):
        """Use the file upload path, including language validation and timestamp adjustment."""
        return media.transcribe_wav(self.wav, self.root, language, clip_languages=True,
                                    audio_start_ms=300, **options)

    def test_russian_success_and_auto(self):
        """Trust existing source-clock cues and preserve ordinary auto-detection."""
        self.snapshot.invoke_mod.return_value = [{"transcription": self.cues}]
        report = self.run_clip()
        self.detect.assert_not_called()
        self.assertEqual(report["recognitionModel"], GIGAAM_MODEL)
        self.assertEqual(report["segments"][0]["startMs"], 300)
        self.detect.return_value = "ru"
        self.assertEqual(self.run_clip("auto")["recognitionProvider"], GIGAAM_ID)
        self.detect.assert_called_once()
        self.whisper.assert_not_called()

    def test_two_disjoint_probes_recover_before_publishing(self):
        """A mismatch is local to this clip and appears in the first published report."""
        values = []

        def probe(path, output, **options):
            """Verify PCM identity and a mandatory confidence check."""
            self.assertTrue(options["require_confidence"])
            with wave.open(str(path), "rb") as stream:
                self.assertEqual(stream.getnframes(), 96000)
                values.append(stream.readframes(1)[0])
            return "ar"

        self.detect.side_effect = probe
        drafts = []
        report = self.run_clip(publish=lambda name, body: drafts.append(body["language"]))
        self.assertEqual(values, [1, 2])
        self.assertEqual(self.whisper.call_args.args[2], "ar")
        self.assertEqual(drafts[0], "ar")
        self.assertEqual(report["language"], "ar")
        self.assertNotIn("languageMode", report)
        self.assertIn("ar", report["recognitionWarning"])
        self.assertEqual(report["recognitionFallback"], {
            "reason": "language-mismatch", "requestedLanguage": "ru", "detectedLanguage": "ar",
            "from": GIGAAM_ID, "to": "whisper",
        })

    def test_no_consensus_does_not_override(self):
        """Disagreement, weak scores or unsupported languages preserve the requested fallback."""
        for languages in (["ar", "en"], ["ar", None], ["ru"], [None], ["unknown"]):
            with self.subTest(languages=languages):
                self.detect.side_effect = languages
                report = self.run_clip()
                self.assertEqual(report["recognitionFallback"]["reason"], "empty-transcription")
                self.assertEqual(self.whisper.call_args.args[2], "ru")
                self.assertEqual(report["language"], "ru")

    def test_short_clip_and_limited_studio(self):
        """Live and RU/EN paths do not admit a new language or launch extra probes."""
        media.transcribe_wav(self.wav, self.root, "ru")
        self.write_wav(3)
        self.assertEqual(self.run_clip()["language"], "ru")
        self.detect.assert_not_called()

    def test_provider_fault_or_invalid_cue_keeps_original_fallback(self):
        """Neither a process error nor broken timestamps count as a language mismatch."""
        self.snapshot.invoke_mod.side_effect = [ValueError("broken worker"), [{"transcription": [{"text": "bad"}]}]]
        for _ in range(2):
            self.assertEqual(self.run_clip()["recognitionFallback"]["reason"], "recognition-failed")
        self.detect.assert_not_called()

    def test_third_party_and_auto_russian_do_not_trigger_override(self):
        """Retain the user's providers and an already detected language."""
        self.provider.return_value = "custom.russian"
        self.assertEqual(self.run_clip()["language"], "ru")
        self.detect.assert_not_called()
        self.provider.return_value = GIGAAM_ID
        self.detect.return_value = "ru"
        self.assertEqual(self.run_clip("auto")["language"], "ru")
        self.detect.assert_called_once()

    def test_cli_confidence_must_agree_with_json(self):
        """An absent, ambiguous or changed diagnostic format cannot change the language."""
        line = b"whisper_full_with_state: auto-detected language: ar (p = 0.997521)\r\n"
        self.assertTrue(_confident_language(line, "ar"))
        for invalid in (b"", line * 2, line.replace(b"997521", b"810000")):
            self.assertFalse(_confident_language(invalid, "ar"))
        self.assertFalse(_confident_language(line, "ru"))

    def test_cancel_between_probes_never_launches_second(self):
        """Cancellation takes priority over a speculative language change."""
        self.detect.return_value = "ar"
        with patch.object(media, "check_cancelled", side_effect=[None, media.AnalysisCancelled()]):
            with self.assertRaises(media.AnalysisCancelled):
                self.run_clip()
        self.detect.assert_called_once()
        self.whisper.assert_not_called()

    def test_provider_metadata_and_cancellation(self):
        """Ignore malformed detection metadata and release the shared lock on cancellation."""
        from voice_studio.speech import recognition

        with patch.object(recognition, "ready", return_value=True), \
             patch.object(recognition, "run_analysis_process") as run, \
             patch.object(recognition, "read_whisper_output", return_value={"result": ["ar"]}):
            self.assertIsNone(recognition.detect_whisper_language(self.wav, self.root / "test"))
            run.side_effect = media.AnalysisCancelled()
            with self.assertRaises(media.AnalysisCancelled):
                recognition.detect_whisper_language(self.wav, self.root / "test", require_confidence=True)
            self.assertFalse(recognition.LOCK.locked())

    def test_graph_windows_keep_corrected_language_and_mark_mixed(self):
        """One window's recovered language must not relabel a genuinely multilingual file."""
        from voice_studio.graph.media_graph_ingest import merge_window_language

        seen = set()
        result = {"language": "ru"}
        fallback = {"reason": "language-mismatch", "detectedLanguage": "ar"}
        corrected = dict(language="ar", segments=self.cues, recognitionWarning="ar", recognitionFallback=fallback)
        merge_window_language(result, corrected, "ru", seen)
        self.assertEqual(result["language"], "ar")
        self.assertEqual(result["recognitionFallback"], fallback)
        merge_window_language(result, dict(language="ru", segments=self.cues), "ru", seen)
        self.assertEqual(result["language"], "ru")
        self.assertNotIn("recognitionFallback", result)
        self.assertIn("разные языки", result["recognitionWarning"])
