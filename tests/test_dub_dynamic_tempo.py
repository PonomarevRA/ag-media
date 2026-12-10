from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import Mock

from voice_studio.synthesis.dub_tempo_stage import prepare_tempo_plan

if find_spec("numpy"):
    import numpy as np

    from voice_studio.synthesis.dub_dynamic_tempo import FRAMES_PER_MS, RATE, shorten_lead_in
    from voice_studio.synthesis.dub_phoneme_tempo import aligned_words


@skipUnless(find_spec("numpy"), "Requires the optional speech runtime")
class DynamicTempoTests(TestCase):
    def test_keeps_late_clause_entirely_outside_atempo(self):
        text = "Похоже без разряда тебе не понять, как это больно.".casefold()
        timing = [
            ("похоже", 400, 900), ("без", 1000, 1300), ("разряда", 1350, 1770),
            ("тебе", 1820, 2210), ("не", 2220, 2530), ("понять,", 2540, 3080),
            ("как", 3080, 3290), ("это", 3300, 3500), ("больно.", 3520, 4060),
        ]
        words = aligned_words(text, [{"text": word, "offsets": {"from": start, "to": end}}
                                     for word, start, end in timing], 4100)
        audio = np.full(4100 * FRAMES_PER_MS, .1, dtype=np.float32)
        audio[3060 * FRAMES_PER_MS:3110 * FRAMES_PER_MS] = .002
        before = audio.copy()
        accelerate = Mock(side_effect=lambda a, speed: a[:round(len(a) / speed)])
        result, report = shorten_lead_in(audio, text, words, accelerate)
        self.assertEqual(report["protectedTailText"], "как это больно.")
        self.assertEqual(report["prefixSpeed"], 1.10)
        cut = round(report["protectedTailFromMs"] * FRAMES_PER_MS)
        np.testing.assert_array_equal(result[cut - report["removedFrames"]:], audio[cut:])
        np.testing.assert_array_equal(before, audio)
        self.assertEqual(len(accelerate.call_args.args[0]), cut)

        audio[:] = .1
        unchanged, report = shorten_lead_in(audio, text, words, accelerate)
        self.assertIsNone(report)
        self.assertIs(unchanged, audio)
        self.assertEqual(accelerate.call_count, 1)

    def test_does_not_call_acceleration_for_a_short_cue(self):
        audio = np.zeros(2 * RATE, dtype=np.float32)
        accelerate = Mock()
        result, report = shorten_lead_in(audio, "вперёд, райчу!", [], accelerate)
        self.assertIs(result, audio)
        self.assertIsNone(report)
        accelerate.assert_not_called()


class DynamicTempoPlanTests(TestCase):
    def test_only_schedules_long_russian_cues(self):
        long = {"dubLanguage": "ru", "renderedStartMs": 0, "renderedEndMs": 3500,
                "targetText": "Ну что, малыш, пришёл похвастаться питомцем?"}
        short = {**long, "renderedEndMs": 2200, "targetText": "Вперёд, Райчу!"}
        self.assertEqual([row["index"] for row in prepare_tempo_plan(
            [short, long, {**long, "dubLanguage": "en"}], mode="phrases")], [1])
