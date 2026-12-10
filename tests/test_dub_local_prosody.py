"""Check safe matrix decisions, reordered timing, and bounded audio edits."""

from array import array
from unittest import TestCase
from unittest.mock import patch

from voice_studio.prosody.anchor_matrix import SpeechUnit, compare_blocks, compare_units, timed_units, validate_block_plan
from voice_studio.prosody.matrix_semantics import MatrixSemantics
from voice_studio.synthesis.dub_local_prosody import Correction, _render_curve, correction_curve
from voice_studio.synthesis.video_dub import clean_cues


def heard(*words):
    """Build known speech timings with 100 ms gaps on the fixture clock."""
    return [SpeechUnit(word, index * 400, index * 400 + 300) for index, word in enumerate(words)]


class LocalProsodyTests(TestCase):
    def test_block_order_is_used_to_render_and_align_a_different_translation(self):
        plan = validate_block_plan({"sourceBlocks": ["behind you", "run"],
                                    "translatedBlocks": ["за спиной", "беги"], "spokenOrder": [1, 0]})
        matrix = compare_blocks(heard("behind", "you", "run"), heard("беги", "за", "спиной"), plan, "en", "ru")
        self.assertEqual([(pair["row"], pair["column"], pair["blockId"]) for pair in matrix["anchors"]],
                         [(1, 0, 1), (0, 1, 0)])
        self.assertEqual(matrix["rows"][0]["endMs"], 700)
        self.assertEqual(matrix["columns"][1]["startMs"], 400)
        cues, _ = clean_cues({"sourceLanguage": "en", "dubLanguage": "ru", "cues": [
            {"startMs": 0, "endMs": 1600, "speaker": 1, "sourceText": "Behind you! Run!",
             "targetText": "Спиной вперёд!", "prosodyBlockPlan": plan}]}, 1600)
        self.assertEqual(cues[0]["targetText"], "беги за спиной")

    def test_duplicate_spoken_order_and_ambiguous_timed_matches_are_rejected(self):
        with self.assertRaises(ValueError):
            validate_block_plan({"sourceBlocks": ["one", "two"], "translatedBlocks": ["раз", "два"],
                                 "spokenOrder": [0, 0]})
        rows = compare_units(heard("Райчу"), heard("Райчу", "райчу"))
        self.assertEqual(len(rows["cells"]), 2)
        self.assertEqual(rows["anchors"], [])

    def test_cross_script_names_and_reciprocal_meanings_are_distinct(self):
        source, dub = heard("ライチュウ", "strong", "Пикачу"), heard("сильный", "Райчу")
        translations = {"strong": "сильный", "сильный": "strong"}
        def translate(payload, *, timeout):
            """Return fully scripted results for this local translator contract fixture."""
            return {"status": "ready", "translations": [translations.get(word, word) for word in payload["texts"]]}
        with patch("voice_studio.prosody.matrix_semantics.request_translation", side_effect=translate):
            meanings, status = MatrixSemantics("en", "ru").match(source, dub)
        matrix = compare_units(source, dub, meanings)
        self.assertEqual(status, "reciprocal-local-translation")
        self.assertEqual([item["basis"] for item in matrix["anchors"]], ["translated-both-ways", "phonetic-spelling"])
        self.assertEqual(phonetic_labels(matrix), ["raichu"])

    def test_japanese_token_offsets_recover_names_within_a_larger_segment(self):
        words = timed_units([{"text": "ポケモンライチュー", "offsets": {"from": 0, "to": 900}, "tokens": [
            {"text": "ポケモン", "offsets": {"from": 0, "to": 350}},
            {"text": "ライ", "offsets": {"from": 350, "to": 620}},
            {"text": "チュー", "offsets": {"from": 620, "to": 900}},
        ]}], "ポケモンはライチュウ", "ja", 900)
        self.assertEqual(words, [SpeechUnit("ポケモン", 0, 350), SpeechUnit("ライチュー", 350, 900)])

    def test_curve_edges_and_quiet_samples_keep_the_dub_clock(self):
        anchors = [Correction(100, 280, 460, 1.4, 2.)]
        curve = correction_curve(anchors, 600)
        self.assertEqual(curve[0], (0, 0., 0.))
        self.assertEqual(curve[14], (280, 1.4, 2.))
        self.assertEqual(curve[-1], (600, 0., 0.))
        before = (array('h', [2000] * 7200).tobytes() + bytes(20 * 48)
                  + array('h', [2000] * 6720).tobytes())
        output = _render_curve(before, before, anchors, curve)
        self.assertEqual(len(output), len(before))
        self.assertEqual(output[300 * 48:320 * 48], before[300 * 48:320 * 48])
        self.assertEqual(output[:100 * 48], before[:100 * 48])
        self.assertEqual(output[460 * 48:], before[460 * 48:])
        self.assertNotEqual(output, before)


def phonetic_labels(matrix):
    """Read only the phonetic cells of a sparse score matrix."""
    return [cell["label"] for cell in matrix["cells"] if cell["basis"] == "phonetic-spelling"]
