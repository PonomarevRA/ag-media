"""Regression checks for unaccelerated dubbing and isolated Russian references."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from unittest import TestCase
from unittest.mock import Mock, patch

from voice_studio.synthesis import omni_dub, omnivoice, video_dub


def line(speaker, text, start=0):
    """Make a Russian cue with enough room for a medium-length sentence."""
    return dict(speaker=speaker, dubLanguage="ru", targetText=text, startMs=start, endMs=start + 4000)


LONG = "Сегодня мы узнаем, что лежит в этой коробке."


class OmniDubTests(TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.ref = {1: {"text": "ありがとう", "path": "source.wav"}}

    def test_scoped_plan(self):
        """Ignore foreign speakers, non-Japanese samples and English translations."""
        cues = [line(1, "Старт!"), line(2, "Ой"), line(1, LONG), line(3, "Так"), line(3, LONG),
                dict(line(1, LONG), spokenText="Идём!"), dict(line(1, "Нет"), dubLanguage="en")]
        refs = {**self.ref, 2: {"text": "そう"}, 3: {"text": "Спасибо"}}
        self.assertEqual(omni_dub.anchor_plan(cues, refs), {1: (3, [1, 6])})

    def test_reject_bad_transcript_and_voice(self):
        """A missing word or a weak voice match invalidates the entire prompt."""
        raw = self.folder / "raw.wav"
        raw.write_bytes(b"pcm")
        with patch.object(omni_dub, "scorer_ready", return_value=True), \
                patch.object(omni_dub, "transcribe", side_effect=["Привет", LONG, LONG]), \
                patch.object(omni_dub, "speaker_cosine", side_effect=[.49, .75]) as score:
            for expected in [False, False, True]:
                self.assertEqual(omni_dub.verify_reference(self.ref[1], raw, LONG, monotonic()+10), expected)
            self.assertEqual(score.call_count, 2)

    def test_dry_prompt_is_temporary_and_never_chained(self):
        """Render the later anchor once, preserving order and fallback provenance."""
        calls = []

        def render(cue, index, refs, window, folder, deadline):
            """Overwrite raw.wav on every call as the real worker does."""
            calls.append(index)
            if index != 2:
                self.assertEqual(Path(refs[1]["path"]).read_bytes(), b"2")
                self.assertIs(refs[1]["fallback"], self.ref[1])
            (folder / "raw.wav").write_bytes(str(index).encode())
            return b"\x10\x01" * video_dub.RATE, window[0], window[0]+1000, 1, 1000, index == 3

        cues = [line(1, "Старт!"), line(1, LONG, 4000), line(1, "Да!", 8000)]
        windows = [(c["startMs"], c["endMs"]) for c in cues]
        with patch.object(video_dub, "dub_provider", return_value="omnivoice"), \
                patch.object(video_dub, "render_cue", side_effect=render), \
                patch.object(omni_dub, "verify_reference", return_value=True):
            rows = video_dub.create_dialogue_track(cues, self.ref, windows, 12000, self.folder, "dialogue.wav")
        self.assertEqual(calls, [2, 1, 3])
        self.assertEqual([r.get("russianReferenceCue") for r in rows], [2, None, None])
        self.assertFalse(list(self.folder.rglob("reference-*.wav")))

    def test_missing_verifier_keeps_source(self):
        """Unavailable local verification still permits ordinary dubbing."""
        render = Mock(return_value="take")
        with patch.object(omni_dub, "verify_reference", side_effect=ValueError("offline")):
            takes, prompts = omni_dub.prepare_references([line(1, "Старт!"), line(1, LONG)], self.ref,
                                                         render, self.folder, self.folder, monotonic()+10)
        self.assertEqual((takes, prompts), ({2: "take"}, {}))

    def test_preserve_tempo_without_cutting(self):
        """Shift to the start when needed and reject overflow without trimming speech."""
        pcm = b"\x10\x01" * video_dub.RATE
        cue = dict(startMs=0, endMs=1100)
        with patch.object(video_dub, "speech_edges", return_value=(0, video_dub.RATE)), \
                patch.object(video_dub, "change_tempo", return_value=pcm) as tempo:
            result = video_dub.fit_cue_voice(pcm, cue, (200, 800), self.folder, natural_tempo=True)
            self.assertEqual(result, (pcm, 0, 1000, 1))
            self.assertTrue(all(call.args[1] == 1 for call in tempo.call_args_list))
            self.assertIsNone(video_dub.fit_cue_voice(pcm, dict(cue, endMs=800), (0, 800), self.folder,
                                                      natural_tempo=True))
            video_dub.fit_cue_voice(pcm, dict(cue, tempo=1.1), (0, 800), self.folder, natural_tempo=True)
            self.assertEqual(tempo.call_args.args[1], 1.1)

    def test_duration_only_for_requested_dub(self):
        """Leave standalone cloning and non-Japanese sources at their estimated pace."""
        estimator = Mock()
        estimator.estimate_duration.side_effect = [40, 40] * 4
        args = estimator, "Старт!", "ありがとう", 50
        self.assertAlmostEqual(omnivoice.duration_seconds(*args), 1.6)
        self.assertAlmostEqual(omnivoice.duration_seconds(*args, russian_dub=True), 1.952)
        args = estimator, "Старт!", LONG, 50
        self.assertAlmostEqual(omnivoice.duration_seconds(*args, russian_dub=True), 1.6)
        self.assertAlmostEqual(omnivoice.duration_seconds(*args, russian_dub=True, localized=True), 1.9688)
