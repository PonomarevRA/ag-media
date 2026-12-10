from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch
import wave

from voice_studio.synthesis.dub_tempo_stage import prepare_tempo_plan, validated_updates

if find_spec("numpy"):
    import numpy as np
    from voice_studio.audio.voiced_timing import BLEND, RATE, shorten
    from voice_studio.synthesis.dub_phoneme_tempo import aligned_words, render_spans, vowel_boundaries


def recognized(text, start, end):
    return {"text": text, "offsets": {"from": start, "to": end}}


@skipUnless(find_spec("numpy"), "Requires the optional speech runtime")
class VowelTimingTests(TestCase):
    def test_resolves_stress_and_keeps_final_word(self):
        text = "присе́ла тут."
        rows = [recognized("Присела", 100, 600), recognized("тут.", 640, 850)]
        runs = [(a * 24, b * 24, 180) for a, b in [(110, 205), (225, 445), (460, 580), (680, 800)]]
        words = aligned_words(text, rows, 1000)
        vowels = vowel_boundaries(text, words, runs)
        self.assertEqual([(v.letter, v.stressed) for v in vowels], [("и", False), ("е", True), ("а", False)])
        self.assertEqual(vowel_boundaries(text, words, [runs[0], runs[2], runs[3]]), [])
        self.assertEqual(aligned_words(text, [recognized("пришла", 100, 600), rows[1]], 1000), [])

    def test_phase_match_leaves_samples_outside_overlap_bit_exact(self):
        clock = np.arange(RATE, dtype=np.float32) / RATE
        audio = .2 * np.sin(2 * np.pi * 200 * clock)
        changed, edits = shorten(audio, [((4800, 10_800, 200.), .13)])
        self.assertEqual(len(edits), 1)
        edit = edits[0]
        self.assertEqual(len(audio) - len(changed), edit.shift)
        np.testing.assert_array_equal(audio[:edit.start], changed[:edit.start])
        np.testing.assert_array_equal(audio[edit.start + edit.shift + BLEND:], changed[edit.start + BLEND:])
        self.assertLess(abs(edit.pitch_before_hz - edit.pitch_after_hz), 1)

    def test_worker_preserves_clock_and_pads_reclaimed_time(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "dry.wav"
            output = Path(directory) / "wet.wav"
            dry = ((np.arange(2000) % 500) + 1).astype("<i2").tobytes()
            with wave.open(str(source), "wb") as audio:
                audio.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                audio.writeframes(dry)
            plan = [{"index": 0, "start": 100, "stop": 1200, "text": "пример"}]
            with patch("voice_studio.synthesis.dub_phoneme_tempo.shorten_dialogue_cue",
                       side_effect=lambda audio, *_: (audio[:-48], [{"removedFrames": 48}])):
                self.assertEqual(render_spans(source, output, plan, None)[0]["removedFrames"], 48)
            with wave.open(str(output), "rb") as audio:
                wet = audio.readframes(2000)
            self.assertEqual(wet, dry[:2304] + bytes(96) + dry[2400:])


class TempoPlanTests(TestCase):
    def test_uses_actual_frame_count_and_validates_edits(self):
        plan = prepare_tempo_plan([{"dubLanguage": "ru", "renderedStartMs": 1000, "renderedEndMs": 2000,
                                   "renderedFrames": 24001, "targetText": "текст", "spokenText": "те́кст"}])
        self.assertEqual(plan, [{"index": 0, "start": 24000, "stop": 48001, "text": "те́кст"}])
        row = {"index": 0, "removedFrames": 25, "edits": [{"removedFrames": 25}]}
        self.assertEqual(validated_updates(plan, [row]), [(0, 23976, 1, row["edits"])])
        with self.assertRaises(ValueError):
            validated_updates(plan, [{**row, "removedFrames": 10}])
