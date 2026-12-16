"""Behavior checks for automatic OmniVoice take ranking and source isolation."""

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic
from unittest import TestCase
from unittest.mock import patch
import wave

from voice_studio.synthesis import dub_take_selection as rank, video_dub as dub


def metrics(text, cosine=.7, distance=3):
    """Simulate the three independent values returned by the local worker."""
    return dict(text=text, cosine=cosine, bandErrorDb=distance)


class TakeSelectionTests(TestCase):
    def setUp(self):
        """Keep trial audio and ranker scratch files isolated for each test."""
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.source = self.folder / "reference-dialogue.wav"
        self.source.touch()
        self.cue = dict(speaker=1, targetText="Вперёд, Райчу!", startMs=0, endMs=2000, dubLanguage="ru")
        self.deadline = monotonic() + 120
        self.takes = [rank.Take((b"pcm", False), b"raw", i, False) for i in range(3)]

    def test_correct_words_take_priority_and_ties_are_stable(self):
        """Never trade a missing name for a convincing voice or frequency match."""
        target = self.cue["targetText"]
        rows = [rank.measure(target, metrics("Вперёд", .99, 0)),
                rank.measure(target, metrics("Вперед, Райчу!", .6, 3)),
                rank.measure(target, metrics(target, .6, 3))]
        self.assertEqual(rank.choose(rows), 1)
        rows[2] = rank.measure(target, metrics(target, .59, 1))
        self.assertEqual(rank.choose(rows), 2)
        rows[1] = rank.measure(target, metrics(target, .84, 3))
        self.assertEqual(rank.choose(rows), 1)

    def test_second_reader_only_compares_tied_finalists(self):
        """Apply a complete second opinion only within the best word error group."""
        target = self.cue["targetText"]
        observed = [metrics(target, .73), metrics("Вперёд"), metrics(target, .7)]
        second = [{"transcription": [{"text": t}]} for t in ["Вперёд, Лайчу!", target]]
        report = {}
        with patch.object(rank, "evaluate", return_value=observed), \
                patch.object(rank.recognition, "ready", return_value=True), \
                patch.object(rank, "is_replacement", return_value=False), \
                patch.object(rank.recognition, "run_whisper", return_value=second) as verify:
            result = rank.select(self.takes, target, self.source, (0, 2000), self.deadline, report)
        self.assertIs(result, self.takes[2])
        self.assertEqual(report["selected"], 3)
        self.assertFalse(report["needsReview"])
        self.assertEqual([p.name for p, _ in verify.call_args.args[0]], ["0.wav", "2.wav"])
        self.assertNotIn("Лайчу", str(report))

    def test_secondary_decoder_cannot_override_a_large_voice_loss(self):
        """One disputed word must not erase a large identity margin at equal primary WER."""
        rows = [dict(wordErrorRate=0, whisperErrorRate=.33, quality=.64),
                dict(wordErrorRate=0, whisperErrorRate=0, quality=.52)]
        self.assertEqual(rank.choose(rows), 0)
        rows[0]["whisperErrorRate"] = 4
        self.assertEqual(rank.score(rows[0]), .54)

    def test_unavailable_or_incomplete_metrics_keep_first(self):
        """Do not compare partial reports, invalid measurements or interrupted decodes."""
        item = metrics("Тест")
        for value in [[item], [item, item, metrics("Тест", float("nan"))], [item] * 4]:
            report = {}
            with patch.object(rank, "evaluate", return_value=value):
                result = rank.select(self.takes, "Тест", self.source, (0, 2000), self.deadline, report)
            self.assertIs(result, self.takes[0])
            self.assertEqual(report["status"], "unavailable")
        with patch.object(rank, "evaluate", side_effect=subprocess.TimeoutExpired("test", 1)):
            self.assertIs(rank.select(self.takes, "Тест", self.source, (0, 2000), self.deadline, {}), self.takes[0])

    def test_restore_raw_winner_and_reject_out_of_slot(self):
        """The verified anchor and exported track must use the same fitting take."""
        report = {}
        seeds = []

        def generate(model, job, demo):
            """Make the third take longer than the entire cue."""
            seeds.append(job["seed"])
            frames = dub.RATE * (3 if len(seeds) == 3 else 1)
            with dub.open_pcm(job["output"]) as audio:
                audio.writeframes(bytes([len(seeds), 1]) * frames)

        with patch.object(dub, "dub_provider", return_value="omnivoice"), \
                patch.object(dub, "generate", side_effect=generate), \
                patch.object(rank, "evaluate", return_value=[metrics("Вперёд, Райчу!"), metrics("Ошибка")]):
            fitted = dub.render_cue(self.cue, 1, {1: {}}, (0, 2000), self.folder, self.deadline, selection=report)
        self.assertEqual(seeds, [420, 1429, 2438])
        self.assertEqual(report["eligible"], 2)
        self.assertEqual(fitted[3], 1)
        with wave.open(str(self.folder/"raw.wav")) as audio:
            self.assertEqual(audio.readframes(audio.getnframes()), fitted[0])

    def test_skip_manual_tempo_other_engines_and_disabled_selection(self):
        """Retain the old render contract whenever the caller controls timing or opts out."""
        fitted = (b"\x10\x01" * dub.RATE, 0, 1000, 1, 1000, False)
        for engine, options, enabled in [("omnivoice", {"tempo": 1.0}, True), ("qwen", {}, True),
                                         ("omnivoice", {}, False), ("omnivoice", {"dubLanguage":"en"}, True)]:
            with patch.object(rank, "available", return_value=True), \
                    patch.object(dub, "dub_provider", return_value=engine), \
                    patch.object(dub, "render_cue", return_value=fitted) as render:
                rows = dub.create_dialogue_track([{**self.cue, **options}], {1:{}}, [(0,2000)], 2000,
                                                 self.folder, "dialogue.wav", rank_takes=enabled)
            self.assertNotIn("selection", render.call_args.kwargs)
            self.assertNotIn("takeSelection", rows[0])
