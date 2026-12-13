"""Verify the spoken script independently of model weights or network availability."""

from unittest import TestCase
from unittest.mock import Mock, patch

from voice_studio.synthesis.pronunciation import Pronunciation, prepare_reading, preview
from voice_studio.synthesis.speech_metrics import measure
from voice_studio.synthesis.video_dub import clean_cues


RULES = [{"from": "API", "to": "эй пи ай"}, {"from": "AG API", "to": "интерфейс"},
         {"from": "интерфейс", "to": "другое слово"}, {"from": "Серж", "to": "Сёрдж"}]


class PronunciationTests(TestCase):
    """Cover separate written/spoken forms and language-sensitive boundaries."""

    def test_longest_phrase_and_single_pass(self):
        """One rule cannot rewrite another rule's output, even for an overlapping phrase."""
        self.assertEqual(preview("AG API, API. Серж и Сержа. 5 минут.", "ru", RULES),
                         {"spokenText": "интерфейс, эй пи ай. Сёрдж и Сержа. Пять минут.", "matches": 3})
        self.assertEqual(preview("api, myAPI, API2, API, 5.", "en", RULES),
                         {"spokenText": "api, myAPI, API2, эй пи ай, 5.", "matches": 1})

    def test_urls_code_and_metacharacters(self):
        """Terms are literal and do not rewrite domain names, code, paths or email addresses."""
        terms = RULES + [{"from": "C++", "to": "си плюс плюс"}]
        domain = "example.com"
        text = f"API.ru, www.{domain}/API, https://test.org/API, API@{domain}, /tmp/API, `API`"
        self.assertEqual(Pronunciation(terms).apply(text + ". C++!", 500), (text + ". си плюс плюс!", 1))

    def test_validate_entire_batch(self):
        """Reject duplicate terms, unsupported types and large expansions before synthesis."""
        for bad in (None, {}, [None], RULES * 2, RULES * 13, [{"from": "x", "to": ""}],
                    [{"from": "A", "to": 1}], [{"from": ".", "to": "dot"}],
                    [{"from": "ok", "to": "x" * 101}], [{"from": "a", "to": "b", "regex": True}]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                preview("ok", "ru", bad)
        with self.assertRaisesRegex(ValueError, "слишком длинный"):
            preview("A " * 6, "ru", [{"from": "A", "to": "b" * 100}])

    def test_video_cues_preserve_captions_and_override(self):
        """The translation stays editable while a reviewed line supersedes shared rules."""
        cue = {"startMs": 0, "endMs": 1500, "targetText": "Серж, API и 5 минут.",
               "sourceText": "Line one.", "speaker": 1}
        manual = {**cue, "startMs": 1500, "endMs": 3500, "spokenText": "Серж, API."}
        data = {"sourceLanguage": "en", "dubLanguage": "ru", "cues": [cue, manual], "pronunciation": RULES}
        (first, second), _ = clean_cues(data, 3500)
        self.assertEqual(first["targetText"], cue["targetText"])
        self.assertEqual(first["spokenText"], "Сёрдж, эй пи ай и пять минут.")
        self.assertTrue(first["automaticSpokenText"])
        self.assertEqual(second["spokenText"], "Серж, API.")
        self.assertNotIn("automaticSpokenText", second)
        self.assertNotIn("spokenText", cue)

    def test_scoring_handles_whisper_acronyms_without_excusing_other_words(self):
        """Allow only applied initialisms and retain the unexpanded error rate for audits."""
        rules = RULES + [{"from": "SQL", "to": "эс кью эл"}]
        reading, aliases = prepare_reading("Серж проверил API.", "ru", rules)
        self.assertEqual(aliases.recognized("SQL, API и Серж."), "SQL, эй пи ай и Серж.")
        with patch("voice_studio.synthesis.speech_metrics.speaker_cosine", return_value=.8), \
                patch("voice_studio.synthesis.speech_metrics.transcribe", return_value="Сёрдж проверил API."):
            metrics = measure(None, "ru", reading["spokenText"], None, Mock(), aliases=aliases)
        self.assertEqual(metrics["whisper_word_error_rate"], 0)
        self.assertGreater(metrics["whisper_literal_word_error_rate"], 0)
