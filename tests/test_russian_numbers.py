"""Exercise numeric pronunciation and the existing synthesis entry points."""

import json
from pathlib import Path
from time import monotonic
from unittest import TestCase
from unittest.mock import patch

from voice_studio.synthesis.engines import generate
from voice_studio.synthesis.russian_numbers import normalize_russian_numbers
from voice_studio.synthesis.video_dub import clean_cues, fit_cue_voice, render_cue


class RussianNumberTests(TestCase):
    def test_dates_and_years_follow_calendar_context(self):
        examples = {
            "16 июня 2016 года.": "Шестнадцатое июня две тысячи шестнадцатого года.",
            "Шестнадцатое июня 2016 года.": "Шестнадцатое июня две тысячи шестнадцатого года.",
            "Это случилось 26 декабря 2015 года.": "Это случилось двадцать шестого декабря две тысячи пятнадцатого года.",
            "Дата 2000-02-29.": "Дата двадцать девятого февраля двухтысячного года.",
            "Встречу перенесли на 3 марта.": "Встречу перенесли на третье марта.",
            "В 1999 г.": "В тысяча девятьсот девяносто девятом году.",
            "Мы договорились к 2024 году.": "Мы договорились к две тысячи двадцать четвёртому году.",
            "31.02.2021": "31.02.2021",
        }
        self.check_examples(examples)

    def test_common_numeric_forms_and_units(self):
        examples = {
            "На 3.5 сантиметрах.": "На трёх с половиной сантиметрах.",
            "Ширина рамки — 3,5 см. Допуск — 0,2 мм.": "Ширина рамки — три с половиной сантиметра. Допуск — ноль целых две десятых миллиметра.",
            "Точность 98,2%, рост +3,5%.": "Точность девяносто восемь целых две десятых процента, рост плюс три с половиной процента.",
            "До 3,2 кг и 10 000 ₽.": "До трёх целых двух десятых килограмма и десять тысяч рублей.",
            "В 08:05.": "В восемь часов пять минут.",
            "Период 5–7 ч.": "Период от пяти до семи часов.",
            "На 3-м этаже.": "На третьем этаже.",
            "К 2000 участникам.": "К двум тысячам участникам.",
            "С 5 с половиной километрами.": "С пятью с половиной километрами.",
            "До 0,5 кг.": "До половины килограмма.",
            "Отмерь 3/4 л.": "Отмерь три четвёртых литра.",
            "До 1/2 л.": "До половины литра.",
            "Контроль ±2,0 мм.": "Контроль плюс-минус два миллиметра.",
            "До 08:05.": "До восьми часов пяти минут.",
        }
        self.check_examples(examples)

    def test_identifiers_and_ambiguous_versions_are_preserved(self):
        examples = ("GW150914 и 86-X1", "IPv4 10.1.0.7", "версия 2.5", "SDK v1.2.3",
                    "https://x.test/2015", "@".join(("a12", "example.com")), "+7 (912) 123-45-67")
        self.check_examples({text: text for text in examples})

    def check_examples(self, examples):
        """Check both the exact Russian wording and repeatability."""
        for raw, expected in examples.items():
            with self.subTest(raw=raw):
                actual = normalize_russian_numbers(raw)
                self.assertEqual(actual, expected)
                self.assertEqual(normalize_russian_numbers(actual), expected)

    def test_dubbing_preserves_source_text_and_explicit_override(self):
        target = "Обсерватория приняла сигнал 26 декабря 2015 года."
        row = {"startMs":0, "endMs":4000, "speaker":1, "sourceText":"Original text", "targetText":target}
        metadata = {"sourceLanguage":"en", "dubLanguage":"ru", "cues":[row]}
        cue = clean_cues(metadata, 5000)[0][0]
        self.assertEqual(cue["targetText"], target)
        self.assertIn("двадцать шестого декабря две тысячи пятнадцатого года", cue["spokenText"])
        row["spokenText"] = target
        self.assertEqual(clean_cues(metadata, 5000)[0][0]["spokenText"], target)

    def test_prepared_cue_can_use_leading_space_within_its_own_interval(self):
        prepared = {"startMs": 8500, "endMs": 11730, "automaticSpokenText": True}
        expected = (b"speech", 8500, 11703, 1.69)
        with patch("voice_studio.synthesis.video_dub.fit_voice", side_effect=[None, expected]) as fit:
            self.assertEqual(fit_cue_voice(b"input", prepared, (8720, 11730), None), expected)
            self.assertEqual(fit.call_args.args[2], (8500, 11730))
        with patch("voice_studio.synthesis.video_dub.fit_voice", return_value=None) as fit:
            self.assertIsNone(fit_cue_voice(b"input", {**prepared, "tempo": 1.5}, (8720, 11730), None))
            fit.assert_called_once()

    def test_dub_passes_the_prepared_voice_text_to_the_engine(self):
        target = "Рамка шириной 3,5 см."
        row = {"startMs": 100, "endMs": 1100, "speaker": 1, "sourceText": "Original", "targetText": target}
        metadata = {"sourceLanguage": "en", "dubLanguage": "ru", "cues": [row]}
        prompts = {1: {"path": "source.wav", "text": "Original"}}
        fitted = (b"voice", 100, 1100, 1.0)
        for override, expected in ((None, "Рамка шириной три с половиной сантиметра."), (target, target)):
            with (
                self.subTest(override=override),
                patch("voice_studio.synthesis.video_dub.generate") as engine,
                patch("voice_studio.synthesis.video_dub.read_voice_pcm", return_value=b"voice"),
                patch("voice_studio.synthesis.video_dub.fit_cue_voice", return_value=fitted),
            ):
                row["spokenText"] = override
                cue = clean_cues(metadata, 1200)[0][0]
                render_cue(cue, 1, prompts, (100, 1100), Path("."), monotonic()+1)
                job = engine.call_args.args[1]
                self.assertEqual(job["text"], expected)
                self.assertTrue(job["verbatimText"])
                self.assertEqual(cue["targetText"], target)

    def test_direct_generation_normalizes_only_russian_targets(self):
        for language, verbatim, expected in (
            ("ru", False, "Ширина три с половиной сантиметра."),
            ("ru", True, "Ширина 3,5 см."),
            ("en", False, "Ширина 3,5 см."),
        ):
            with self.subTest(language=language, verbatim=verbatim), patch(
                "voice_studio.synthesis.engines.commercial_voice.generate"
            ) as worker:
                job = {"language":language, "text":"Ширина 3,5 см.", "verbatimText":verbatim, "output":"unused.wav"}
                generate("qwen", job, False)
                sent = json.loads(worker.call_args.args[1])
                self.assertEqual(sent["text"], expected)
                self.assertNotIn("verbatimText", sent)
                self.assertEqual(job["text"], "Ширина 3,5 см.")
