"""Exercise explicit-language routing without external models or a running server."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from voice_studio.speech import recognition

WORD = ["-sow", "-ml", "1"]


class KnownLanguageTests(unittest.TestCase):
    """Check opt-in isolation and the failure path before any provisional JSON is used."""

    def test_dispatch(self):
        """Reject unsupported model, CLI, language, thread settings and transcription modes."""
        from voice_studio.speech.whisper_assets import BASE_SHA256
        policy = recognition.inference_pilot
        model = recognition.MODEL
        choose = recognition._known_candidate
        with (TemporaryDirectory() as tmp, patch.object(policy, "ROOT", Path(tmp) / "Contents/Resources"),
              patch.object(policy, "digest", return_value=BASE_SHA256) as digest,
              patch.dict(os.environ, AG_MEDIA_PILOT="1", VOICE_WHISPER_CLI="", AG_WHISPER_KNOWN="1")):
            name = "known-whisper-cli.exe" if os.name == "nt" else "known-whisper-cli"
            binary = Path(tmp) / "Contents/Resources/bin" / name
            self.assertIsNone(choose("hi", model, WORD, 4))
            binary.parent.mkdir(parents=True)
            binary.touch(mode=0o700)
            for language in ("hi", "ru"):
                self.assertEqual(choose(language, model, WORD, 4), binary)
            for language in ("auto", "en", "fr"):
                self.assertIsNone(choose(language, model, WORD, 4))
            for options in ([], ["-tr"], WORD + ["-tr"]):
                self.assertIsNone(choose("hi", model, options, 4))
            self.assertIsNone(choose("hi", model, WORD, 8))
            self.assertIsNone(choose("ru", recognition.SMALL_MODEL, WORD, 4))
            for env in ({"AG_MEDIA_PILOT": "0"}, {"AG_WHISPER_KNOWN": "0"}, {"VOICE_WHISPER_CLI": "custom"}):
                with patch.dict(os.environ, env):
                    self.assertIsNone(choose("hi", model, WORD, 4))
            digest.return_value = "other-weights"
            self.assertIsNone(choose("ru", model, WORD, 4))

    def test_language_mismatch(self):
        """A wrong language must not overwrite the real output or escape to Studio."""
        good = {"result": {"language": "hi"}, "transcription": []}
        calls = []
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "clip"

            def respond(command, **kwargs):
                """Only the retry uses a correct language."""
                self.assertFalse(output.with_suffix(".json").exists())
                calls.append(command[0])
                prefix = Path(command[command.index("-of") + 1])
                result = good if len(calls) == 2 else {"result": {"language": "en"}, "transcription": []}
                prefix.with_suffix(".json").write_text(json.dumps(result))

            with (patch.object(recognition, "ready", return_value=True),
                  patch.object(recognition, "current_cli", return_value=Path("stock")),
                  patch.object(recognition, "_known_candidate", return_value=Path("candidate")),
                  patch.object(recognition, "run_analysis_process", side_effect=respond)):
                result = recognition.run_whisper([(output.with_suffix(".wav"), output)],
                                                 "hi", WORD, None, 4, 600, 3)
            self.assertEqual(calls, ["candidate", "stock"])
            self.assertEqual(result, [good])
            self.assertEqual(json.loads(output.with_suffix(".json").read_text()), good)

    def test_timeout(self):
        """Never retry a cancelled or expired candidate."""
        with patch.object(recognition, "_whisper_attempt", side_effect=subprocess.TimeoutExpired("cli", 1)) as run:
            with self.assertRaises(subprocess.TimeoutExpired):
                recognition._try_cpu_candidate("trial", "cpu-known-sampler", ["stock"], (), None, "hi", 1)
            self.assertEqual(run.call_count, 1)

    def test_recorded_pairs(self):
        """Check both A/B orders, word timing hashes and decoder controls in the saved run."""
        artifact = Path(__file__).resolve().parent / "fixtures/whisper-known.jsonl"
        header, *pairs = [json.loads(line) for line in artifact.read_text().splitlines()]
        self.assertEqual(header["cpu_threads"], 4)
        self.assertNotEqual(header["binaries"]["v7"], header["binaries"]["v8"])
        self.assertEqual(len(pairs), 10)
        by_mode = {}
        for pair in pairs:
            self.assertTrue(pair["exact"])
            before, after = pair["runs"]["v7"], pair["runs"]["v8"]
            self.assertEqual(before["timed_sha256"], after["timed_sha256"])
            self.assertEqual(before["sample_runs"], after["sample_runs"])
            key = (pair["language"], tuple(pair["options"]))
            by_mode.setdefault(key, set()).add(tuple(pair["order"]))
        self.assertEqual(set(by_mode), {
            ("hi", tuple(WORD)), ("ru", tuple(WORD)), ("ru", ()),
            ("ru", ("-bs", "1", "-bo", "1", "-nf")),
            ("ru", ("-tp", "0", "-tpi", "0.4", "-lpt", "1")),
        })
        for orders in by_mode.values():
            self.assertEqual(orders, {("v7", "v8"), ("v8", "v7")})

    def test_thread_only_pairs(self):
        """Isolate thread count by holding the binary and the input WAV constant."""
        folder = Path(__file__).resolve().parent / "fixtures"
        header, *pairs = [json.loads(line) for line in (folder / "whisper-threads.jsonl").read_text().splitlines()]
        self.assertEqual(header["cpu_threads"], {"v7": 4, "v8": 8})
        self.assertEqual(header["binaries"]["v7"], header["binaries"]["v8"])
        controls = [json.loads(line) for line in (folder / "whisper-known.jsonl").read_text().splitlines()]
        self.assertEqual(header["model"], controls[0]["model"])
        expected = {row["wav"]: row["runs"]["v7"]["timed_sha256"] for row in controls[1:]}
        self.assertEqual(len(pairs), 4)
        self.assertEqual(sorted(row["language"] for row in pairs), ["hi", "hi", "ru", "ru"])
        for pair in pairs:
            self.assertTrue(pair["exact"])
            self.assertEqual(pair["options"], WORD)
            for mode in ("v7", "v8"):
                self.assertEqual(pair["runs"][mode]["timed_sha256"], expected[pair["wav"]])


class ThreadAllowanceTests(unittest.TestCase):
    """The standalone CLI can request spare slots without changing Studio's budget."""

    def test_limits(self):
        """Check explicit choices, host ceilings, missing locks and custom CLIs."""
        import importlib.util
        file = Path(__file__).resolve().parents[1] / "scripts/known_words.py"
        spec = importlib.util.spec_from_file_location("known_words", file)
        runner = importlib.util.module_from_spec(spec)
        with patch("sys.path", list(sys.path)):
            spec.loader.exec_module(runner)
        choose = runner.select_threads
        with (patch.object(runner.resources, "host_threads", return_value=14),
              patch.object(runner.resources, "fcntl", object()),
              patch.dict(os.environ, AG_WHISPER_THREADS_KNOWN="8", VOICE_CPU_BUDGET="14",
                         VOICE_ASR_PARALLEL="1", VOICE_RESOURCE_PROFILE="", VOICE_WHISPER_CLI="")):
            self.assertEqual(choose(8, None, qualified=True), 8)
            self.assertEqual(choose(8, 3, qualified=True), 3)
            self.assertEqual(choose(2, None, qualified=True), 2)
            self.assertEqual(choose(7, None, qualified=True), 4)
            self.assertEqual(choose(8, None, qualified=False), 4)
            for change in ({"VOICE_CPU_BUDGET": "6"}, {"VOICE_WHISPER_CLI": "custom"},
                           {"AG_WHISPER_THREADS_KNOWN": ""}, {"VOICE_ASR_PARALLEL": "0"}):
                with patch.dict(os.environ, change):
                    self.assertEqual(choose(8, None, qualified=True), 4)
            with patch.object(runner.resources, "fcntl", None):
                self.assertEqual(choose(8, None, qualified=True), 4)
            for available, requested in ((4, 8), (8, 9), (0, None)):
                with self.assertRaises(ValueError):
                    choose(available, requested, qualified=True)
