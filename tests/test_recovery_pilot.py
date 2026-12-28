"""Exercise Turbo queue and automatic-language replay with no model or audio data."""
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from voice_studio.core.analysis_cancel import AnalysisCancelled
from voice_studio.speech import asr_recovery as recovery
from voice_studio.speech import recognition as decoder


OPTIONS = ["-mc", "0", "-bs", "1", "-bo", "1", "-nf"]


def report(index):
    """Give each artificial window a distinct cue at a local millisecond offset."""
    return {"result": {"language": "bn"},
            "transcription": [{"text": f"বাংলা {index}", "offsets": {"from": 5, "to": 805}}]}


class RecoveryPilotTests(TestCase):
    """Compare actual CLI routing against fixed artificial worker responses."""

    def setUp(self):
        """Keep all temporary JSON and admission state within this test."""
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {
            "AG_MEDIA_PILOT": "1", "AG_MEDIA_RECOVERY_REUSE": "1", "AG_MEDIA_RECOVERY_QUEUE": "1",
        }, clear=True))
        self.enterContext(patch.object(decoder, "ready", return_value=True))
        self.lease = Mock()
        self.enterContext(patch.object(decoder.memory_budget, "reserve", return_value=self.lease))
        self.enterContext(patch.object(decoder, "current_cli", return_value=Path("stock")))
        self.jobs = [(self.root / f"{i}.wav", self.root / str(i)) for i in range(11)]
        self.windows = [(1000 * i, 1000 * (i + 1)) for i in range(11)]

    def test_require_exact_opt_in_model_binary_and_options(self):
        """Reject overrides, a changed binary and any unmeasured decoding contract."""
        model = self.root / "ggml-large-v3-turbo-q5_0.bin"
        helper = self.root / "reuse-whisper-cli"
        model.touch()
        helper.touch(mode=0o700)
        hashes = {model: "turbo",
                  helper: "d1378f22c635853cbed2a0dbe1499de514922b84e50d76f7afae7e724bcaa2d3",
                  Path("stock"): "9f0512e700391da6766c7e7bd9fac75ca197ac183f2032e036f98035cc246ebb"}
        choose = decoder._recovery_reuse_candidate
        with (patch.object(decoder, "RECOVERY_MODEL", model),
              patch.dict(decoder.whisper_staged.CHECKPOINTS, {model.name: (0, "turbo")}),
              patch.object(decoder.inference_pilot, "accelerator_dir", return_value=self.root),
              patch.object(decoder.inference_pilot, "digest", side_effect=hashes.__getitem__)):
            self.assertEqual(choose(model, OPTIONS, 4), helper)
            self.assertIsNone(choose(model, OPTIONS[:-1], 4))
            self.assertIsNone(choose(model, OPTIONS, 3))
            self.assertIsNone(choose(decoder.MODEL, OPTIONS, 4))
            for key in ("AG_MEDIA_PILOT", "AG_MEDIA_RECOVERY_REUSE", "AG_WHISPER_REUSE",
                        "VOICE_WHISPER_CLI", "VOICE_WHISPER_RECOVERY_MODEL"):
                with self.subTest(key=key), patch.dict(os.environ, {key: "0"}):
                    self.assertIsNone(choose(model, OPTIONS, 4))
            for path in hashes:
                with self.subTest(path=path), patch.dict(hashes, {path: "changed"}):
                    self.assertIsNone(choose(model, OPTIONS, 4))

    def test_bad_helper_reply_retries_stock_before_publication(self):
        """Keep CLI flags and the absolute deadline while discarding invalid trial data."""
        calls = []
        progress = []

        def respond(command, **kwargs):
            """Write a bad candidate then assert the stock retry still owns the destination."""
            calls.append((command, kwargs["timeout"]))
            self.assertFalse(self.jobs[0][1].with_suffix(".json").exists())
            target = Path(command[command.index("-of") + 1]).with_suffix(".json")
            value = report(0) if command[0] == "stock" else {"transcription": []}
            target.write_text(json.dumps(value))

        with (patch.object(decoder, "_recovery_reuse_candidate", return_value=Path("candidate")),
              patch.object(decoder, "run_analysis_process", side_effect=respond)):
            rows = decoder._stock_whisper(self.jobs[:1], "auto", OPTIONS, decoder.RECOVERY_MODEL,
                                          4, 40, 1, progress.append, None)
        self.assertEqual([cmd[0] for cmd, _ in calls], ["candidate", "stock"])
        self.assertEqual(calls[0][0][1:-2], calls[1][0][1:-2])
        self.assertLessEqual(calls[1][1], calls[0][1])
        self.assertEqual(rows, [report(0)])
        self.assertEqual(progress, [1])
        self.lease.release.assert_called_once()
        self.assertFalse(decoder.LOCK.locked())

    def test_encoder_needs_its_own_reservation(self):
        """A refused Core ML lease leaves the CPU path available without invoking a helper."""
        with (patch("voice_studio.speech.encoder_probe.candidate", return_value=Path("probe")),
              patch.object(decoder.memory_budget, "reserve", side_effect=decoder.memory_budget.MemoryBudgetError()),
              patch.object(decoder, "_try_cpu_candidate") as attempt):
            self.assertIsNone(decoder._probe_small(["cli"], self.jobs[0], decoder.SMALL_MODEL, "en", 1))
            attempt.assert_not_called()

    def test_alternate_success_and_cancellation(self):
        """A validated alternate is counted once and cancellation never retries."""
        progress = []
        with (patch.object(decoder, "_recovery_reuse_candidate", return_value=Path("candidate")),
              patch.object(decoder, "_whisper_attempt", return_value=[report(0)]) as run):
            args = (self.jobs[:1], "auto", OPTIONS, decoder.RECOVERY_MODEL, 4, 40, 1, progress.append, None)
            self.assertEqual(decoder._stock_whisper(*args), [report(0)])
            self.assertEqual(run.call_args.args[0], ["candidate", "-m", str(decoder.RECOVERY_MODEL),
                                                    "-l", "auto", "-oj", *OPTIONS, "-ng", "-t", "4"])
            run.side_effect = AnalysisCancelled
            with self.assertRaises(AnalysisCancelled):
                decoder._stock_whisper(*args)
        self.assertEqual(run.call_count, 2)
        self.assertEqual(progress, [1])
        self.assertFalse(decoder.LOCK.locked())
        self.assertEqual(self.lease.release.call_count, 2)

    def test_queue_matches_split_outputs_and_auto_retry(self):
        """Exercise the 2+9+1 contract through both paths with the same decoder replies."""
        batches, previews, events = [], [], []

        def watch(command, jobs, timeout, on_window, *, second=None):
            """Check every CLI lane and expose a single rejected final primary window."""
            language = command[command.index("-l") + 1]
            lanes = []
            for call in (command, second):
                if call is None:
                    continue
                self.assertEqual(call[6:16], [*OPTIONS, "-ng", "-t", "4"])
                lanes.append([int(Path(call[i+1]).stem) for i, arg in enumerate(call) if arg == "-f"])
            batches.append((language, lanes, timeout))
            rows = [report(int(path.stem)) for path, _ in jobs]
            if language == "bn" and jobs[-1] == self.jobs[-1]:
                rows[-1] = {"transcription": []}
            if isinstance(on_window, decoder.RecoveryPreview):
                on_window.publish(rows[:2])
            on_window(len(rows))
            return rows

        self.enterContext(patch.object(recovery, "run_whisper", decoder.run_whisper.__wrapped__))
        self.enterContext(patch.object(recovery, "recovery_workers", return_value=2))
        self.enterContext(patch.object(decoder, "recovery_workers", side_effect=lambda jobs, n: min(len(jobs), 2)))
        self.enterContext(patch.object(decoder, "watch_whisper_windows", side_effect=watch))
        self.enterContext(patch.object(decoder, "_recovery_reuse_candidate", return_value=None))
        args = (self.jobs, self.windows, "bn", decoder.RECOVERY_MODEL, "BENGALI", True, previews.append, events.append)
        with patch.dict(os.environ, AG_MEDIA_RECOVERY_QUEUE="0"):
            original = recovery.review_windows(*args)
        self.assertEqual([sum(map(len, lanes)) for _, lanes, _ in batches], [2, 9, 1])
        batches.clear()
        actual = recovery.review_windows(*args)
        self.assertEqual(batches, [("bn", [[1, 2, 4, 6, 8, 10], [0, 3, 5, 7, 9]], 125),
                                   ("auto", [[10]], 40)])
        self.assertEqual(actual, original)
        self.assertEqual(actual[1], 11)
        self.assertEqual([cue[0]["startMs"] for cue in actual[0].values()], [1000*i + 5 for i in range(11)])
        self.assertEqual(previews, [actual[0][0] + actual[0][1]] * 2)

    def test_preview_uses_positions_not_completion_count(self):
        """An early tail result cannot replace window one in the first publication."""
        trace = []
        child = Mock()
        writes = iter(((0, 3), (1,), (2,)))

        def wait(timeout=None):
            """Release one simulated wave of reports, then let the CLI exit cleanly."""
            if timeout is None:
                return 0
            for index in next(writes):
                self.jobs[index][1].with_suffix(".json").write_text(json.dumps(report(index)))
            raise subprocess.TimeoutExpired("cli", timeout)

        child.wait.side_effect = wait
        child.poll.side_effect = [None, None, None, 0, 0]
        progress = decoder.RecoveryPreview(trace.append, trace.append)
        with patch.object(decoder.subprocess, "Popen", return_value=child):
            rows = decoder.watch_whisper_windows(["test"], self.jobs[:4], 125, progress)
        self.assertEqual(trace, [2, 3, [report(0), report(1)], 4])
        self.assertEqual(rows, [report(i) for i in range(4)])

    def test_cancelled_preview_reaps_both_lanes(self):
        """Subscriber cancellation cannot leave either CLI holding the input."""
        children = [Mock(), Mock()]
        for child in children:
            child.poll.return_value = None
        for index in (0, 1):
            self.jobs[index][1].with_suffix(".json").write_text(json.dumps(report(index)))
        progress = decoder.RecoveryPreview(Mock(), Mock(side_effect=AnalysisCancelled))
        with patch.object(decoder.subprocess, "Popen", side_effect=children), self.assertRaises(AnalysisCancelled):
            decoder.watch_whisper_windows(["one"], self.jobs, 125, progress, second=["two"])
        for child in children:
            child.kill.assert_called_once()
