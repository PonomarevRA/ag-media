"""Test request-local speech and face budgets without decoding any private input."""
from concurrent.futures import Future
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

from voice_studio import flow_schedule as scheduler, flow_whisper, mod_runtime
from voice_studio.core import media_resources
from voice_studio.model_manager import Plan
from voice_studio.speech import gigaam, media_transcript, recognition, speaker_diarization
from voice_studio.vision.early_activity import CURRENT


class WhisperLimitTests(unittest.TestCase):
    """Exercise real provider dispatch and CPU selection without loading speech models."""

    def setUp(self):
        """
        Simulate a large host with an eight-thread provider and a two-thread job limit.
        """
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.log = self.root / "events.jsonl"
        self.enterContext(patch.dict(os.environ, {
            "AG_MEDIA_PILOT": "1", "AG_MEDIA_PILOT_EVENTS": str(self.log),
            "AG_MEDIA_PILOT_HOME": str(self.root), "VOICE_CPU_BUDGET": "2",
            "VOICE_MEDIA_MODS_DIR": str(self.root / "mods"), "AG_MEMORY_BUDGET_DIR": str(self.root),
        }, clear=True))
        self.enterContext(patch.object(os, "cpu_count", return_value=14))
        self.enterContext(patch.object(media_resources, "host_threads", return_value=14))
        self.enterContext(patch.object(media_resources, "host_memory_mib", return_value=16384))
        self.enterContext(patch.object(mod_runtime, "REGISTRY", None))
        self.registry = mod_runtime.registry()
        for model in ("builtin.whisper-base", "builtin.whisper-small"):
            self.registry.configure(model, {"threads": 8})
        self.result = {"transcription": [{"text": "synthetic"}]}
        self.wav = self.root / "clip.wav"
        self.output = self.root / "out"
        self.enterContext(patch.object(recognition, "ready", return_value=True))
        self.enterContext(patch.object(recognition, "read_whisper_output", return_value=self.result))
        self.cli = self.enterContext(patch.object(recognition, "run_analysis_process"))

    def test_explicit_request_and_provider_both_bound_primary_and_fallback(self):
        """
        Verify the actual command and its retry, including logged requested and granted widths.
        """
        for profile in ("", "throughput"):
            for requested, expected in ((1, 1), (4, 2), (None, 2)):
                with self.subTest(profile=profile, requested=requested):
                    os.environ["VOICE_RESOURCE_PROFILE"] = profile
                    result = recognition.recognize_result(self.wav, self.output, "en", threads=requested)
                    self.assertEqual(result, self.result)
                    command = self.cli.call_args.args[0]
                    self.assertEqual(command[command.index("-t") + 1], str(expected))
                    attempts = [OSError("candidate unavailable"), [self.result]]
                    with patch.object(recognition, "_reuse_candidate", return_value=Path("trial")), \
                            patch.object(recognition, "_whisper_attempt", side_effect=attempts) as attempt:
                        result = recognition.recognize_result(self.wav, self.output, "auto", threads=requested)
                    self.assertEqual(result, self.result)
                    self.assertEqual(attempt.call_count, 2)
                    for call in attempt.call_args_list:
                        command = call.args[0]
                        self.assertEqual(command[command.index("-t") + 1], str(expected))
                    records = [json.loads(line) for line in self.log.read_text().splitlines()]
                    budget = [row for row in records if row["event"] == "whisper_threads"][-1]
                    self.assertEqual((budget["requested"], budget["configured"], budget["capacity"],
                                      budget["threads"]), (requested, 8, 2, expected))
                    self.assertNotIn("synthetic", self.log.read_text())

    def test_language_detection_and_both_fallback_probes_share_the_decoder_limit(self):
        """
        Exercise automatic routing and recheck both ends of a silent synthetic Russian clip.
        """
        self.registry.configure("builtin.whisper-base", {"threads": 1})
        with wave.open(str(self.wav), "wb") as audio:
            audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            audio.writeframes(bytes(12 * 16000 * 2))
        self.result["result"] = {"language": "en"}
        self.cli.return_value.stderr = b"whisper_full_with_state: auto-detected language: en (p = 0.990000)\n"
        self.enterContext(patch.object(gigaam, "gigaam_ready", return_value=True))
        self.enterContext(patch.object(gigaam, "run_gigaam", return_value=[{"transcription": []}]))
        self.enterContext(patch.object(media_transcript, "temporary_directory", side_effect=TemporaryDirectory))
        for profile in ("", "throughput"):
            for language, probes in (("auto", 1), ("ru", 2)):
                with self.subTest(profile=profile, language=language):
                    self.cli.reset_mock()
                    self.log.write_text("")
                    os.environ["VOICE_RESOURCE_PROFILE"] = profile
                    rows, detected, _, _ = media_transcript.recognize_and_diarize(
                        self.wav, self.output, language, False, False, None, False, lambda event: None,
                        routing={}, clip_languages=language == "ru")
                    self.assertEqual((rows, detected), (self.result["transcription"], "en"))
                    commands = [call.args[0] for call in self.cli.call_args_list]
                    self.assertEqual(["-dl" in cmd for cmd in commands], [True] * probes + [False])
                    self.assertEqual([cmd[cmd.index("-t") + 1] for cmd in commands], ["1"] * (probes + 1))
                    records = [json.loads(line) for line in self.log.read_text().splitlines()]
                    budgets = [entry for entry in records if entry["event"] == "whisper_threads"]
                    self.assertEqual([entry["stage"] for entry in budgets], ["language"] * probes + ["decode"])
                    for entry in budgets:
                        self.assertEqual((entry["requested"], entry["configured"], entry["capacity"],
                                          entry["threads"]), (2, 1, 2, 1))

    def test_language_probe_uses_frozen_selection_and_cannot_exceed_requested_width(self):
        """Retain the selected Small ceiling even after settings change during a run."""
        self.registry.select("speech.asr", "builtin.whisper-small")
        self.registry.configure("builtin.whisper-small", {"threads": 2})
        os.environ["VOICE_CPU_BUDGET"] = "4"
        with mod_runtime.execution_scope():
            self.registry.configure("builtin.whisper-small", {"threads": 8})
            for requested, expected in ((4, "2"), (1, "1")):
                recognition.detect_whisper_language(self.wav, self.output, threads=requested)
                command = self.cli.call_args.args[0]
                self.assertEqual(command[command.index("-t") + 1], expected)
        recognition.detect_whisper_language(self.wav, self.output, threads=8)
        command = self.cli.call_args.args[0]
        self.assertEqual(command[command.index("-t") + 1], "4")

    def test_parallel_diarization_reservation_survives_mod_dispatch(self):
        """
        Six slots leave two for Sherpa, two for interactive work and two for Whisper.
        """
        for profile in ("", "throughput"):
            with self.subTest(profile=profile):
                os.environ.update(VOICE_CPU_BUDGET="6", VOICE_RESOURCE_PROFILE=profile)
                started = Event()
                decoded = Event()

                def diarize(wav, count):
                    """Hold the simulated Sherpa operation until the concurrent CLI starts."""
                    started.set()
                    self.assertTrue(decoded.wait(2))
                    return []

                def decode(command, **kwargs):
                    """Observe the final CPU count while the diarizer still owns its share."""
                    self.assertTrue(started.wait(2))
                    decoded.set()
                    self.assertEqual(command[command.index("-t") + 1], "2")

                self.cli.side_effect = decode
                with patch.object(media_transcript, "detect_turns", side_effect=diarize):
                    result = media_transcript.recognize_and_diarize(
                        self.wav, self.output, "en", True, True, None, False, lambda event: None)
                self.assertEqual(result[0], self.result["transcription"])

    def test_single_slot_serializes_diarization_and_caps_its_worker(self):
        """
        Keep the one-shot Sherpa command and the following Whisper pass on one slot.
        """
        os.environ.update(VOICE_CPU_BUDGET="1", AG_MEDIA_PILOT="0")
        with (patch.object(speaker_diarization, "ready", return_value=True),
              patch.object(speaker_diarization, "runtime_environment", return_value={}),
              patch.object(speaker_diarization, "analysis_check_output", return_value=b"[]") as sherpa):
            media_transcript.recognize_and_diarize(
                self.wav, self.output, "en", True, True, None, False, lambda event: None)
        self.assertEqual(str(sherpa.call_args.args[0][-1]), "1")
        command = self.cli.call_args.args[0]
        self.assertEqual(command[command.index("-t") + 1], "1")
        with self.assertRaises(ValueError):
            recognition.recognize_file(self.wav, self.output, "en", threads=0)
        self.cli.assert_called_once()

    def test_only_automatic_width_allows_calibration_and_recovery_respects_the_job(self):
        """
        A configured four-thread maximum must not enable an eight-thread Hindi profile.
        """
        os.environ["VOICE_CPU_BUDGET"] = "12"
        self.registry.configure("builtin.whisper-base", {"threads": 4})
        with patch.object(recognition, "_hardware_route") as schedule, \
                patch.object(recognition, "_hindi_threads") as tune:
            recognition.recognize_file(self.wav, self.output, "hi", words=True, timeout=600)
            schedule.assert_not_called()
            tune.assert_not_called()
        self.registry.configure("builtin.whisper-base", {})
        route = SimpleNamespace(threads=8, whisper=False)
        with patch.object(recognition, "_hardware_route", return_value=route):
            recognition.recognize_file(self.wav, self.output, "hi", words=True, timeout=600)
            command = self.cli.call_args.args[0]
            self.assertEqual(command[command.index("-t") + 1], "8")
        os.environ["VOICE_CPU_BUDGET"] = "2"
        jobs = [(self.wav, self.output)] * 4
        with patch.object(recognition, "watch_whisper_windows") as watch:
            recognition.run_whisper(jobs, "hi", ["-mc", "0"], None, 4, 125, 12, on_window=list)
        command = watch.call_args.args[0]
        self.assertEqual(command[command.index("-t") + 1], "2")
        self.assertNotIn("second", watch.call_args.kwargs)


class SpeechPolicyTests(unittest.TestCase):
    """Keep the profiled Hindi path reversible under concurrent video work."""

    def setUp(self):
        """Use an eligible host and three independent face tasks."""
        self.enterContext(patch.dict(os.environ, {"AG_MEDIA_PILOT": "1"}, clear=True))
        self.plan = Plan(14, 49152, 9000, 4, True, True)
        self.activity = {"tasks": [Future() for _ in range(3)], "speech_width": 2}
        token = CURRENT.set(self.activity)
        self.addCleanup(CURRENT.reset, token)

    def test_reserve_and_release(self):
        """Under load use the baseline four threads. When a lane finishes, restore the approved six."""
        args = ([1], "hi", flow_whisper.WORD_MODE, recognition.MODEL, 4, None, 600)
        with patch.object(recognition.MANAGER, "plan", return_value=self.plan), \
                patch.object(flow_whisper, "candidate", side_effect=[("cpu", 6), None, ("cpu", 6)]) as choose:
            self.assertIsNone(recognition._hindi_threads(*args))
            self.assertEqual(choose.call_args.kwargs["max_threads"], 4)
            self.activity["tasks"][0].set_result(None)
            self.assertEqual(recognition._hindi_threads(*args), 6)

    def test_detector_cap_only_applies_to_preload(self):
        """Respect smaller manual limits and release the extra reservation after speech."""
        self.assertEqual(scheduler.shared_speech_width(self.plan, 3), 2)
        with patch.dict(os.environ, VOICE_YUNET_WORKERS="1"):
            self.assertEqual(scheduler.shared_speech_width(self.plan, 3), 1)
        with patch.dict(os.environ, AG_MEDIA_PREPARE_WIDTH="1"):
            self.assertEqual(scheduler.face_workers(self.plan, 3, 3, preparing=True), 1)
            self.assertEqual(scheduler.face_workers(self.plan, 3, 3, preparing=False), 3)

    def test_disabled_and_legacy(self):
        """Preserve the old per-lane policy for unshared decoding or opt-outs."""
        for key in ("AG_MEDIA_PILOT", "AG_MEDIA_FLOW_SCHEDULE", "AG_MEDIA_ASR_BUDGET"):
            with patch.dict(os.environ, {key: "0"}):
                self.assertIsNone(scheduler.shared_speech_width(self.plan, 3))
        self.assertEqual(scheduler.whisper_capacity(14, {"workers": [None] * 3}), 6)
