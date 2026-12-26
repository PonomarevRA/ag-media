"""Check local-only clone diagnostics with synthetic audio and controlled ASR scores."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from unittest import TestCase
from unittest.mock import patch

from test_studio import sample
from voice_studio.app.studio import Studio, VOICE_REVISIONS
from voice_studio.synthesis import dub_take_selection as rank
from voice_studio.synthesis.clone_quality import compare, control_key, intrusion_count


class CloneQualityTests(TestCase):
    def test_seed_and_holdout_isolation(self):
        """Never compare a leaked control, a different seed, or a different scoring scale."""
        job = dict(language="ru", comparison_id="ref", text="Привет", seed=1, variant="baseline", accent_mode=None)
        prompts = [("id", "Привет, мир")]
        control = control_key(job, prompts, "qwen", "eres")
        self.assertIsNone(control_key(job, [("ref", "Привет")], "qwen", "eres"))
        self.assertNotEqual(control, control_key(dict(job, seed=2), prompts, "qwen", "eres"))
        self.assertNotEqual(control, control_key(job, prompts, "qwen", "xtts"))

    def test_only_sample_extras_count(self):
        """Stress, ё, digits, duplicates of allowed words and isolated fillers are legitimate."""
        prompt = ["Зелёный ёжик и восемь лис"]
        self.assertEqual(intrusion_count("Ежик и 8", "ёжик и восемь ежик", prompt, "ru"), 0)
        self.assertEqual(intrusion_count("Снова", "снова и лис завтра", prompt, "ru"), 0)
        self.assertEqual(intrusion_count("Снова", "снова лис лис", prompt, "ru"), 2)
        self.assertEqual(intrusion_count("Снова", "Зелёный снова зеле́ный", prompt, "ru"), 2)
        self.assertIsNone(intrusion_count("Снова", "", prompt, "ru"))
        self.assertIsNone(intrusion_count("Снова", "снова", [], "ru"))

    def test_mid_script_hindi(self):
        """Keep vowel marks attached when matching complete Devanagari words."""
        self.assertEqual(intrusion_count("पहले बाद में", "पहले नमस्ते बाद में", ["नमस्ते दुनिया"], "hi"), 1)

    def test_each_dub_take_uses_its_actual_prompt(self):
        """Prefer clean wording over stronger timbre on an equal word-error tie."""
        takes = [rank.Take((b"pcm", False), b"", i, False, prompt)
                 for i, prompt in enumerate(["Оранжевый закат", "Синий вечер"])]
        observed = [dict(text="Уже оранжевый утро", cosine=score, bandErrorDb=2) for score in (.9, .6)]
        report = {}
        with TemporaryDirectory() as directory, patch.object(rank, "evaluate", return_value=observed), \
                patch.object(rank.recognition, "ready", return_value=False):
            result = rank.select(takes, "Уже утро", Path(directory)/"source.wav", (0, 2000),
                                 monotonic() + 60, report)
        self.assertIs(result, takes[1])
        self.assertEqual([r["referenceIntrusions"] for r in report["candidates"]], [1, 0])
        self.assertNotIn("оранжевый", str(report))

    def test_unavailable_is_not_a_regression(self):
        """Missing scores must not turn into zero voice similarity."""
        self.assertEqual(compare({}, None, .2, None)["status"], "unscored")
        previous = dict(speaker_cosine=.7, word_error_rate=.2, id="id", clone_revision="rev")
        self.assertEqual(compare(previous, .68, .25, 0)["status"], "stable")
        self.assertEqual(compare(previous, .72, .3, 0)["status"], "regression")


class CloneStudioTests(TestCase):
    def setUp(self):
        """Run actual queued jobs in a fresh workspace, mocking only local model outputs."""
        self.studio = Studio(Path(self.enterContext(TemporaryDirectory())))
        self.addCleanup(self.studio.worker.shutdown)
        self.text = "Сегодня светит солнце."
        self.source = self.studio.record("ru", self.text, sample())
        self.prompt = self.studio.record("ru", "Оранжевый закат.", self.changed_sample(17))
        self.data = dict(text=self.text, refs=[self.prompt], models=["omnivoice"], comparison=self.source)
        self.enterContext(patch("voice_studio.app.studio.availability", return_value={"omnivoice": {"ready": True}}))
        self.enterContext(patch("voice_studio.app.studio.generate",
                                side_effect=lambda _, job, __: Path(job["output"]).write_bytes(sample())))

    @staticmethod
    def changed_sample(level):
        """Keep the same container and vary a single PCM sample."""
        return sample()[:-2] + bytes((level, 0))

    def take(self, revision, score, heard):
        """Repeat deterministic synthesis against an independent evaluation clip."""
        with patch.dict(VOICE_REVISIONS, omnivoice=("test", revision)), \
                patch("voice_studio.synthesis.speech_metrics.transcribe", return_value=heard) as asr, \
                patch("voice_studio.synthesis.speech_metrics.speaker_cosine", return_value=score):
            key, = self.studio.synthesize("ru", self.data)
            self.studio.worker.submit(lambda: None).result(timeout=20)
        job = self.studio.state("ru")["jobs"][0]
        self.assertEqual((job["id"], job["status"]), (key, "done"))
        asr.assert_called_once()
        return job

    def test_revision_regression_requires_the_same_control(self):
        """A different prompt must never produce a cross-revision comparison."""
        first = self.take("old", .80, self.text)
        self.assertEqual(first["cloneCheck"]["status"], "baseline")
        second = self.take("new", .70, "Сегодня оранжевый светит солнце.")
        report = second["cloneCheck"]
        self.assertEqual(report["referenceIntrusions"], 1)
        self.assertNotIn("оранжевый", str(report))
        self.assertEqual((report["status"], report["cosineDelta"]), ("regression", -.1))
        self.assertEqual(report["previousJob"], first["id"])
        resources = {"speech.embedding-resource", "speech.metric-resource"}
        with patch("voice_studio.app.studio.is_replacement", side_effect=lambda key, default: key in resources):
            alternate = self.take("other", .1, "Сегодня оранжевый светит солнце.")["cloneCheck"]
        self.assertEqual(alternate["status"], "unmatched")
        self.assertEqual(alternate["referenceIntrusions"], 1)
        (self.studio.media / f"{self.prompt}.wav").write_bytes(self.changed_sample(18))
        self.assertEqual(self.take("third", .4, self.text)["cloneCheck"]["status"], "baseline")
        (self.studio.media / f"{self.source}.wav").write_bytes(self.changed_sample(19))
        self.assertEqual(self.take("fourth", .3, self.text)["cloneCheck"]["status"], "baseline")
        with patch("voice_studio.app.studio.scoring_version", return_value="different-scale"):
            self.assertEqual(self.take("fifth", .2, self.text)["cloneCheck"]["status"], "baseline")

    def test_plain_omnivoice_keeps_output_when_asr_busy(self):
        """An unavailable check is not the same as an observed absence of leakage."""
        self.data.pop("comparison")
        with patch("voice_studio.app.studio.recognition_ready", return_value=True), \
                patch("voice_studio.app.studio.transcribe", side_effect=RuntimeError("busy")):
            self.studio.synthesize("ru", self.data)
            self.studio.worker.submit(lambda: None).result(timeout=20)
        job = self.studio.state("ru")["jobs"][0]
        self.assertEqual(job["status"], "done")
        self.assertIsNone(job["cloneCheck"]["referenceIntrusions"])

    def test_auto_never_promotes_reference_leak(self):
        """Even a score above the target must not promote an unexpected sample word."""
        other = self.studio.record("ru", "Второй голос.", sample())
        with patch.object(self.studio.automatic, "enabled", return_value=True), \
                patch("voice_studio.synthesis.speech_metrics.transcribe", return_value="Сегодня оранжевый светит солнце."), \
                patch("voice_studio.synthesis.speech_metrics.speaker_cosine", return_value=.95):
            self.studio.automatic.start("ru", {**self.data, "refs": [self.prompt, other],
                                                "target": 50, "max_attempts": 1, "minutes": 2})
            self.studio.worker.submit(lambda: None).result(timeout=20)
        run, = self.studio.automatic.state("ru")
        self.assertIsNone(run["best_id"])
        self.assertEqual(run["attempts"][0]["outcome"], "review")
