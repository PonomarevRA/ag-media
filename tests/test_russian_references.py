"""Verify isolation and promotion of dry Russian speech across Studio sessions."""

from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from time import monotonic
from unittest import TestCase
from unittest.mock import patch
import wave

from voice_studio.synthesis import dub_take_selection as rank, omni_dub, russian_references as bank, video_dub as dub


class RussianReferenceTests(TestCase):
    def setUp(self):
        """Give each test an isolated persistent database and two distinct voices."""
        self.root = Path(self.enterContext(TemporaryDirectory()))
        with closing(self.connect()) as db, db:
            db.execute("CREATE TABLE profiles(version INTEGER PRIMARY KEY)")
            db.executemany("INSERT INTO profiles VALUES(?)", [(1,), (2,)])
            bank.initialize(db)
        self.raw = self.root / "raw.wav"
        with wave.open(str(self.raw), "wb") as stream:
            stream.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
            stream.writeframes(b"\x80\x04" * 60000)
        self.ref = dict(path=str(self.root / "original.wav"), text="あいうえお", profileVersion=1)
        Path(self.ref["path"]).write_bytes(b"source")
        self.cue = dict(speaker=7, targetText="Сейчас мы всё проверим.", dubLanguage="ru", startMs=0, endMs=4000)
        self.metrics = dict(quality=.61, speakerCosine=.67, bandErrorDb=3, wordErrorRate=0)
        self.selection = dict(status="ranked", needsReview=False, selected=1, candidates=[self.metrics])
        self.deadline = monotonic() + 60
        self.verify = self.enterContext(patch.object(omni_dub, "verify_reference", return_value=True))
        self.bank = bank.RussianReferences(self.connect)
        self.load(self.bank)

    def connect(self):
        """Create a fresh SQLite connection to simulate a process restart."""
        return sqlite3.connect(self.root / "studio.db")

    def load(self, history=None, ref=None, cue=None):
        """Resolve profiles from the current snapshot of the workspace."""
        cue = cue or self.cue
        return (history or bank.RussianReferences(self.connect)).prepare(
            [cue], {cue["speaker"]: ref or self.ref}, self.root, self.deadline)

    def save(self, cue=None):
        """Offer a raw take and publish only accepted samples."""
        self.bank.consider(cue or self.cue, self.ref, self.raw, self.selection, self.deadline)
        self.bank.publish()

    def test_restart_and_identity(self):
        """Version survives renumbering. A different version never inherits speaker seven."""
        self.save()
        prior = self.load(cue=dict(self.cue, speaker=4))[4]
        self.assertEqual(Path(prior["path"]).read_bytes(), self.raw.read_bytes())
        self.assertEqual(prior["text"], self.cue["targetText"])
        self.assertIs(prior["fallback"], self.ref)
        self.assertFalse(self.load(ref=dict(self.ref, profileVersion=2)))

    def test_auto_profile_change_requires_acoustic_evidence(self):
        """Changed source excerpts need a new verification even for a repeated ID."""
        del self.ref["profileVersion"]
        self.cue["voiceProfileId"] = "a" * 32
        self.load(self.bank)
        self.save()
        self.assertFalse(self.load(cue=dict(self.cue, voiceProfileId="b" * 32)))
        Path(self.ref["path"]).write_bytes(b"other span")
        with patch.object(bank, "speaker_cosine", side_effect=[.20, .70]):
            self.assertFalse(self.load())
            self.assertIn(7, self.load())
        mixed = [self.cue, dict(self.cue, voiceProfileId="b" * 32)]
        self.assertFalse(bank.bindings(mixed, {7: self.ref}))

    def test_automatic_audio_identity_is_content_scoped(self):
        """Anonymous profiles cannot fall back to a transient speaker label."""
        del self.ref["profileVersion"]
        self.load(self.bank)
        self.save()
        self.assertIn(7, self.load())
        Path(self.ref["path"]).write_bytes(b"other voice")
        self.assertFalse(self.load())

    def test_reject_weak_manual_and_disputed(self):
        """Neither an excellent spectrum nor correct words alone are sufficient."""
        for overrides in [dict(quality=.89, speakerCosine=.49), dict(bandErrorDb=4.1),
                          dict(wordErrorRate=.1), dict(whisperErrorRate=.1)]:
            with patch.dict(self.metrics, overrides):
                self.save()
        for overrides in [dict(needsReview=True), dict(status="unavailable"), dict(status="single")]:
            with patch.dict(self.selection, overrides):
                self.save()
        for overrides in [dict(tempo=1), dict(pitchSemitones=1), dict(spokenText="Вперёд, Райчу!")]:
            self.save(dict(self.cue, **overrides))
        self.verify.assert_not_called()
        self.verify.return_value = False
        self.save()
        self.assertFalse(self.load())

    def test_capacity_duplicates_and_corruption(self):
        """Keep the top six distinct texts and fall back if the highest WAV is damaged."""
        for i in range(9):
            self.metrics["quality"] = .50 + .01 * i
            self.save(dict(self.cue, targetText=f"Сегодня у нас реплика номер {i}"))
        self.metrics["quality"] = .49
        self.save(dict(self.cue, targetText="Сегодня у нас реплика номер 8!"))
        self.assertTrue(self.load()[7]["text"].endswith("8"))
        with closing(self.connect()) as db, db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM russian_prompts").fetchone()[0], 6)
            db.execute("UPDATE russian_prompts SET audio=x'11' WHERE transcript LIKE '%8'")
        self.assertTrue(self.load()[7]["text"].endswith("7"))

    def test_delete_while_rendering(self):
        """A stale export cannot recreate a deleted profile."""
        self.save()
        self.bank.consider(self.cue, self.ref, self.raw, self.selection, self.deadline)
        with closing(self.connect()) as db, db:
            db.execute("DELETE FROM profiles WHERE version=1")
        self.bank.publish()
        self.assertFalse(self.load())

    def test_no_recursive_learning(self):
        """When a saved prompt wins, avoid passing its descendants to the verifier."""
        self.save()
        self.verify.reset_mock()
        (self.root / "reference-dialogue.wav").touch()

        def render(cue, index, references, window, folder, deadline, *, selection):
            """Report a winning profile-based synthesis."""
            self.assertTrue(references[7]["russianProfileReference"])
            selection.update(self.selection)
            return bytes(48000), 0, 1000, 1, 1000, False

        with patch.object(dub, "dub_provider", return_value="omnivoice"), \
                patch.object(rank, "available", return_value=True), patch.object(dub, "render_cue", side_effect=render):
            result = dub.create_dialogue_track([self.cue], {7: self.ref}, [(0, 4000)], 4000, self.root,
                                               "dub.wav", history=self.bank)
        self.assertTrue(result[0]["russianProfileReference"])
        self.verify.assert_not_called()

    def test_failed_export_does_not_publish(self):
        """Do not publish the pending samples when packaging the dub fails."""
        history = self.bank
        self.bank.consider(self.cue, self.ref, self.raw, self.selection, self.deadline)
        self.assertTrue(history.pending)
        data = dict(sourceLanguage="ja", dubLanguage="ru", cues=[dict(self.cue, sourceText="あいうえお")])
        with patch.object(dub, "source_streams", return_value=(4000, "h264", "aac")), \
                patch.object(dub, "dub_provider", return_value="omnivoice"), patch.object(dub, "ready", return_value=True), \
                patch.object(dub, "prepare_background"), patch.object(dub, "recover_dialogue_reference"), \
                patch.object(dub, "render_reference_tracks", return_value=({7: dict(self.ref, recordedLanguage="ja")}, [])), \
                patch.object(dub, "create_dialogue_track", return_value=[]), patch.object(dub, "follow_source_prosody"), \
                patch.object(dub, "finish_video_dub", side_effect=OSError("disk full")), self.assertRaises(OSError):
            dub.build_video_dub(self.raw, data, self.root, self.root / "dub.zip", history=history)
        self.assertFalse(self.load())

    def test_short_name_prefers_agreement(self):
        """Avoid a regression when a better cosine trades away a short name."""
        rows = [dict(wordErrorRate=0, whisperErrorRate=0, quality=.025),
                dict(wordErrorRate=0, whisperErrorRate=.5, quality=.107)]
        self.assertEqual(rank.choose(rows, "Вперёд, Райчу!"), 0)
        self.assertEqual(rank.choose(rows, "Достаточно длинная фраза для сравнения."), 1)

    def test_standalone_baseline_checks_original(self):
        """A single standalone prompt needs a real comparison and independent ASR."""
        Path(self.ref["path"]).write_bytes(self.raw.read_bytes())
        self.load(self.bank, cue=dict(self.cue, speaker=1))
        text = self.cue["targetText"]
        row = dict(text=text, cosine=.69, bandErrorDb=1.8)
        with patch.object(rank, "available", return_value=True), patch.object(rank, "evaluate", return_value=[row]):
            self.bank.standalone(self.ref, self.raw, text, self.root, self.deadline)
        self.verify.assert_called_once()
        self.bank.publish()
        self.assertIn(7, self.load())

    def test_cached_render_failure_retries_original(self):
        """An unreadable cached prompt must not block an original-source retry."""
        self.save()
        prompt = self.load()
        fit = (bytes(48000), 0, 1000, 1, 1000)
        with patch.object(dub, "dub_provider", return_value="omnivoice"), \
                patch.object(dub, "generate", side_effect=[ValueError(), ValueError(), None]) as generate, \
                patch.object(dub, "fit_generated_take", return_value=fit):
            take = dub.render_cue(self.cue, 1, prompt, (0, 4000), self.root, self.deadline)
        self.assertTrue(take[-1])
        self.assertEqual(generate.call_args.args[1]["references"], [self.ref])
