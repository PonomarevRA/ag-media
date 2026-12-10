from importlib.util import find_spec
from unittest import TestCase, skipUnless

from voice_studio.synthesis.dub_tempo_stage import validated_updates

if find_spec("numpy"):
    import numpy as np

    from voice_studio.synthesis.dub_dynamic_tempo import shorten_speech_runs
    from voice_studio.synthesis.dub_pace import FRAMES_PER_MS, articulation_plan


@skipUnless(find_spec("numpy"), "Requires the optional speech runtime")
class DubPaceTests(TestCase):
    def test_excludes_internal_pause_and_uses_complete_morpheme_counts(self):
        first, second = 800 * FRAMES_PER_MS, 1100 * FRAMES_PER_MS
        speech = np.full(2100 * FRAMES_PER_MS, .14, dtype=np.float32)
        speech[first:second] = .002
        words = [("объяснение", "объяснение", 100, 800), ("продолжилось", "продолжилось", 1100, 2050)]

        speed, pauses, report = articulation_plan(speech, words, counts={"объяснение": 4, "продолжилось": 5})
        self.assertEqual(speed, 1.10)
        self.assertEqual(pauses, [(first, second)])
        self.assertEqual((report["morphemeCount"], report["pauseCount"], report["pauseMs"]), (9, 1, 300.0))
        self.assertEqual(report["morphemesPerSecond"], 5.0)
        self.assertEqual(articulation_plan(speech, words, counts={"объяснение": 4})[2]["morphemeCount"], None)
        self.assertEqual(articulation_plan(speech, words, counts={"объяснение": 7, "продолжилось": 7})[0], 1.)

    def test_never_accelerates_the_measured_pause_samples(self):
        audio = np.arange(2400 * FRAMES_PER_MS, dtype=np.float32) / (2400 * FRAMES_PER_MS)
        first, second = 1000 * FRAMES_PER_MS, 1300 * FRAMES_PER_MS
        result = shorten_speech_runs(audio, [(first, second)], 1.10, lambda a, speed: a[:round(len(a) / speed)])
        start = round(first / 1.10)
        np.testing.assert_array_equal(result[start:start + second - first], audio[first:second])


class PaceAuditTests(TestCase):
    def test_only_phrase_mode_accepts_a_measured_but_unchanged_cue(self):
        plan = [{"index": 1, "start": 2400, "stop": 98400, "text": "пример"}]
        edits = [{"removedFrames": 0, "status": "kept", "reason": "articulation-rate"}]
        changes = [{"index": 1, "removedFrames": 0, "edits": edits}]
        self.assertEqual(validated_updates(plan, changes, mode="phrases"), [(1, 96000, 0, edits)])
        with self.assertRaises(ValueError):
            validated_updates(plan, changes)
