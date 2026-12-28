"""Keep selective clip recovery bounded and aligned to the source signal."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import wave

from voice_studio import mod_runtime
from voice_studio.speech import asr_recovery, recognition
from voice_studio.speech.asr_recovery import accepted_cues, recover_clip, retry_spans, window_plan
from voice_studio.speech.recognition import watch_whisper_windows


def cue(start, end, text):
    """Build a transcript phrase in the original PCM clock."""
    return {"startMs": start, "endMs": end, "text": text}


def report(text, start=0, end=10_000, language="bn"):
    """Build a minimal Whisper JSON output for one independent window."""
    return {"result": {"language": language},
            "transcription": [{"text": text, "offsets": {"from": start, "to": end}}]}


class RecoveryProviderTests(TestCase):
    """Exercise real provider dispatch with synthetic audio and scripted decoder results."""

    def setUp(self):
        """
        Use an isolated registry and two seconds of PCM without opening real weights.
        """
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.wav = self.root / "source.wav"
        with wave.open(str(self.wav), "wb") as audio:
            audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            audio.writeframes(bytes(16000 * 2 * 2))
        self.bad = [cue(0, 2000, "\ufffd")]
        self.english = [report("Try again", end=2000, language="en")]
        self.enterContext(patch.dict("os.environ", {
            "VOICE_MEDIA_MODS_DIR": str(self.root / "mods"),
            "AG_MEMORY_BUDGET_DIR": str(self.root / "budget"),
        }, clear=True))
        self.enterContext(patch.object(mod_runtime, "REGISTRY", None))
        self.registry = mod_runtime.registry()
        self.cli = self.enterContext(patch.object(recognition, "watch_whisper_windows", return_value=self.english))
        self.decoder_ready = self.enterContext(patch.object(recognition, "ready", return_value=True))
        self.turbo = self.enterContext(patch.object(asr_recovery, "ready", return_value=True))

    def test_recovery_uses_the_checkpoint_in_the_cli_for_trust_and_progress(self):
        """
        Permit an English insertion in Hindi only when the command runs Turbo.
        """
        base = recognition.MODEL
        small = recognition.SMALL_MODEL
        turbo = recognition.RECOVERY_MODEL
        live = base.with_name("ggml-base-q5_1.bin")
        for selected, available, expected, label in (
            ("builtin.whisper-base", False, base, "whisper-base"),
            ("builtin.whisper-base", True, base, "whisper-base"),
            ("builtin.whisper-small", False, small, "whisper-small"),
            ("builtin.whisper-small", True, small, "whisper-small"),
            ("builtin.whisper-live", True, live, "whisper-live"),
            ("builtin.whisper-recovery", True, turbo, "whisper-turbo"),
            (None, False, base, "whisper-base"),
            (None, True, turbo, "whisper-turbo"),
        ):
            with self.subTest(selected=selected, available=available):
                self.registry.select("speech.asr", selected)
                self.turbo.return_value = available
                self.cli.reset_mock()
                events = []
                rows, evidence = recover_clip(self.wav, self.root, self.bad, "hi", emit=events.append)
                self.cli.assert_called_once()
                command = self.cli.call_args.args[0]
                self.assertEqual(command[command.index("-m") + 1], str(expected))
                self.assertEqual(evidence["model"], label)
                self.assertEqual(events[-1]["detail"], label)
                if label == "whisper-turbo":
                    self.assertEqual(rows, [cue(0, 2000, "Try again")])
                    self.assertEqual(evidence["unresolved"], [])
                else:
                    self.assertEqual(rows, [])
                    self.assertEqual(evidence["unresolved"], [{"startMs": 0, "endMs": 2000}])

    def test_user_provider_does_not_inherit_turbo_trust(self):
        """
        Route the named batch to an enabled user package and keep the repair unresolved.
        """
        provider = "builtin.custom-asr"
        catalog = self.registry.create_template(provider, "asr-seconds")
        entry = next(row for row in catalog["mods"] if row["id"] == provider)
        self.registry.enable(provider, entry["fingerprint"])
        self.registry.select("speech.asr", provider)
        with patch("voice_studio.mods.snapshot.execute", return_value=self.english) as worker:
            rows, evidence = recover_clip(self.wav, self.root, self.bad, "hi")
        self.cli.assert_not_called()
        worker.assert_called_once()
        self.assertEqual(worker.call_args.args[0].origin, "user")
        self.assertIsNone(worker.call_args.args[2]["model"])
        self.assertEqual(evidence["provider"], provider)
        self.assertEqual(evidence["model"], provider)
        self.assertEqual(rows, [])
        self.assertEqual(evidence["unresolved"], [{"startMs": 0, "endMs": 2000}])

    def test_unavailable_explicit_turbo_remains_a_failed_attempt(self):
        """
        Keep the selected provider visible when its weights are missing.
        """
        self.registry.select("speech.asr", "builtin.whisper-recovery")
        self.turbo.return_value = False
        self.decoder_ready.return_value = False
        rows, evidence = recover_clip(self.wav, self.root, self.bad, "hi")
        self.cli.assert_not_called()
        self.decoder_ready.assert_called_once_with(recognition.RECOVERY_MODEL)
        self.assertEqual((evidence["model"], evidence["status"]), ("whisper-turbo", "failed"))
        self.assertEqual(rows, [])
        self.assertEqual(evidence["unresolved"], [{"startMs": 0, "endMs": 2000}])

    def test_alternate_retry_keeps_one_snapshot_across_a_settings_change(self):
        """
        Change the registry between decodes without changing the running clip.
        """
        self.registry.select("speech.asr", "builtin.whisper-recovery")

        def decode(command, jobs, timeout, on_window):
            """
            Switch the next run to Base while simulating an empty primary result.
            """
            if command[command.index("-l") + 1] == "hi":
                self.registry.select("speech.asr", "builtin.whisper-base")
                return [{"transcription": []}]
            return self.english

        self.cli.side_effect = decode
        rows, evidence = recover_clip(self.wav, self.root, self.bad, "hi")
        self.assertEqual(rows, [cue(0, 2000, "Try again")])
        self.assertEqual(evidence["model"], "whisper-turbo")
        self.assertEqual(self.cli.call_count, 2)
        for call in self.cli.call_args_list:
            command = call.args[0]
            self.assertEqual(command[command.index("-m") + 1], str(recognition.RECOVERY_MODEL))

    def test_base_false_acceptances_and_unresolved_ranges_on_labelled_hi_en(self):
        """
        Count decisions on labelled two-second intervals, including a valid code switch.

        These measure policy with supplied candidates, independently of ASR accuracy.
        """
        self.registry.select("speech.asr", "builtin.whisper-base")
        hindi = "फिर कोशिश करें"
        english = "Try again"
        labels = (
            ("hi", hindi, report(hindi, language="hi")),
            ("hi", hindi, report(english, language="en")),
            ("hi", english, report(english, language="en")),
            ("en", english, report(english, language="en")),
        )
        for available in (False, True):
            with self.subTest(available=available):
                self.turbo.return_value = available
                false_accepts = unresolved = 0
                for language, reference, candidate in labels:
                    self.cli.return_value = [candidate]
                    rows, evidence = recover_clip(self.wav, self.root, self.bad, language)
                    false_accepts += sum(row["text"] != reference for row in rows)
                    unresolved += len(evidence["unresolved"])
                self.assertEqual((false_accepts, unresolved), (0, 2))


class ASRRecoveryTests(TestCase):
    def test_recovery_uses_two_lanes_only_for_independent_windows_with_capacity(self):
        """Only split small independent batches when concurrent analysis still has headroom."""
        from voice_studio.core.media_resources import MediaResources
        from voice_studio.speech import recognition

        jobs = [(Path(f"{i}.wav"), Path(str(i))) for i in range(5)]
        with (TemporaryDirectory() as ledger,
              patch.dict("os.environ", {"AG_MEMORY_BUDGET_DIR": ledger}, clear=True),
              patch.object(recognition, "pilot_resources", return_value=MediaResources(14, 49152)) as budget,
              patch.object(recognition, "ready", return_value=True),
              patch.object(recognition, "watch_whisper_windows") as watch):
            for options, count, cores, memory, parallel in (
                    (["-mc", "0"], 5, 14, 49152, True), (["-mc", "0"], 2, 14, 49152, True),
                    (["-mc", "0"], 1, 14, 49152, False), (["-mc", "0"], 3, 14, 24576, True),
                    (["-mc", "0"], 2, 12, 49152, False), (["-mc", "0"], 3, 14, 16384, False),
                    (["-mc", "1"], 2, 14, 49152, False), (["-mc", "0"], 4, 12, 16384, True),
                    (["-mc", "0"], 5, 8, 49152, False), (["-mc", "0"], 5, 14, 8192, False),
                    (["-mc", "1"], 5, 14, 49152, False)):
                budget.return_value = MediaResources(cores, memory)
                recognition.run_whisper.__wrapped__(jobs[:count], "bn", options, None, 4, 125, 1, on_window=list)
                self.assertEqual(watch.call_args.args[1], jobs[:count])
                self.assertEqual("second" in watch.call_args.kwargs, parallel)
                if parallel:
                    for lane, cmd in enumerate((watch.call_args.args[0], watch.call_args.kwargs["second"])):
                        paths = [cmd[i + 1] for i, arg in enumerate(cmd) if arg == "-f"]
                        self.assertEqual(paths, [str(wav) for wav, _ in jobs[lane:count:2]])
            budget.return_value = MediaResources(14, 49152)
            with patch.dict("os.environ", {"VOICE_ASR_PARALLEL": "0"}):
                self.assertEqual(recognition.recovery_workers(jobs, 4), 1)

    def test_parallel_retries_keep_the_source_order_and_count_each_result_once(self):
        """The faster lane can finish before the first excerpt is ready."""
        with TemporaryDirectory() as folder:
            jobs = [(Path(folder) / f"{i}.wav", Path(folder) / str(i)) for i in range(4)]
            script = (
                "import json,sys; from pathlib import Path; "
                "[Path(p).with_suffix('.json').write_text(json.dumps({'transcription':[int(Path(p).name)]})) "
                "for p in sys.argv[1:]]"
            )
            commands = [[sys.executable, "-c", script, *[str(p) for _, p in jobs[i::2]]] for i in range(2)]
            progress = []
            rows = watch_whisper_windows(commands[0], jobs, 5, progress.append, second=commands[1])
            self.assertEqual([r["transcription"] for r in rows], [[0], [1], [2], [3]])
            self.assertEqual(progress[-1], 4)
            self.assertEqual(progress, sorted(set(progress)))

    def test_common_deadline_keeps_a_completed_second_lane(self):
        """A stalled first decoder cannot erase the other lane's completed window."""
        with TemporaryDirectory() as folder:
            jobs = [(Path(folder) / f"{i}.wav", Path(folder) / str(i)) for i in range(2)]
            stalled = [sys.executable, "-c", "import time; time.sleep(60)"]
            completed = [sys.executable, "-c",
                         "import json, sys; from pathlib import Path; "
                         "Path(sys.argv[1]).write_text(json.dumps({'transcription':[1]}))",
                         str(jobs[1][1].with_suffix(".json"))]
            progress = []
            rows = watch_whisper_windows(stalled, jobs, 1.5, progress.append, second=completed)
            self.assertEqual(rows, [None, {"transcription": [1]}])
            self.assertEqual(progress, [1])

    def test_failed_second_process_reaps_the_other_decoder(self):
        """An unavailable second worker cannot leave an orphan holding the recording."""
        from unittest.mock import Mock
        first = Mock()
        first.poll.return_value = None
        with patch("voice_studio.speech.recognition.subprocess.Popen", side_effect=[first, OSError("fork")]):
            with self.assertRaises(OSError):
                watch_whisper_windows(["one"], [], 5, list, second=["two"])
        first.kill.assert_called_once()
        first.wait.assert_called_once()

    def test_retries_decoder_loops_without_removing_isolated_english_or_native_text(self):
        rows = [cue(0, 1000, "গুগল Chrome খুলুন"), cue(1000, 2000, "Check Google Chrome."),
                cue(2000, 4000, "మారిని మారిని మారిని మారిని మారిని మారిని")]
        repeats = ("Here you can see passport photo maker", "Go down")
        rows.extend(cue(i * 2000, (i + 1) * 2000, repeats[i % 2]) for i in range(2, 8))
        self.assertEqual(retry_spans(rows, "bn"), ([(2000, 16000)], set(range(2, 9))))

    def test_windows_split_on_nearby_pause_and_are_bounded(self):
        windows = window_plan([(3000, 29000), (31000, 1000000)], [10720, 19000])
        self.assertEqual(windows[:3], [(3000, 10720), (10720, 19000), (19000, 29000)])
        self.assertLessEqual(len(windows), 12)
        self.assertLessEqual(sum(end - start for start, end in windows), 100000)
        self.assertTrue(all(0 < end - start <= 10000 for start, end in windows))
        tail = window_plan([(0, 23870)], [])
        self.assertTrue(all(5000 <= end - start <= 10000 for start, end in tail))
        self.assertEqual(tail[-1][1], 23870)

    def test_accepted_cues_keep_english_and_native_text_without_using_padded_timestamps(self):
        native = report("বাংলা লেখা এবং Passport Photo ছোট\ufffd")
        self.assertEqual(accepted_cues(native, 7000, 9000, "BENGALI", True),
                         [cue(7000, 9000, "বাংলা লেখা এবং Passport Photo")])
        english = report("Click the upload button.", language="en")
        self.assertEqual(accepted_cues(english, 7000, 9000, "BENGALI", True),
                         [cue(7000, 9000, "Click the upload button.")])
        hindi = report("नीचे चले आइए।", language="hi")
        self.assertEqual(accepted_cues(hindi, 7000, 9000, "BENGALI", True), [])

    def test_retry_preserves_neighboring_text_and_reports_unresolved_span(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            wav = root / "full.wav"
            with wave.open(str(wav), "wb") as audio:
                audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                audio.writeframes(bytes(16000 * 2 * 5))
            clean = cue(0, 1000, "Look at this example")
            bad = cue(1000, 5000, "মোটামোটামোটামোটামোটামোটামোটামোটা")
            with patch("voice_studio.speech.asr_recovery.ready", return_value=True), patch(
                "voice_studio.speech.asr_recovery.run_whisper",
                return_value=[report("এখানে দেখুন", 0, 2200)],
            ) as decode:
                rows, evidence = recover_clip(wav, root, [clean, bad], "bn")
            self.assertEqual(rows, [clean, cue(1000, 3200, "এখানে দেখুন")])
            self.assertEqual(decode.call_args.args[1], "bn")
            self.assertEqual(evidence["unresolved"], [{"startMs": 3200, "endMs": 5000}])
            with wave.open(str(root / "asr-retry-0.wav")) as excerpt:
                self.assertEqual(excerpt.getnframes(), 64000)

    def test_subscribers_see_validated_prefix_before_remaining_windows(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            wav = root / "full.wav"
            with wave.open(str(wav), "wb") as audio:
                audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                audio.writeframes(bytes(16000 * 2 * 24))
            bad = cue(0, 24000, "మారిని మారిని మారిని మారిని మారిని మారిని")
            order = []
            prefix = []

            def decode(jobs, *args, on_window):
                """Record when a retry starts and return valid independent outputs."""
                order.append(("decode", len(jobs)))
                return [report("বাংলা এবং English") for _ in jobs]

            def publish(cues):
                """Capture only fully decoded cues available at the first boundary."""
                order.append(("publish", len(cues)))
                prefix.extend(cues)

            with patch("voice_studio.speech.asr_recovery.ready", return_value=True), patch(
                "voice_studio.speech.asr_recovery.run_whisper", side_effect=decode,
            ):
                rows, _ = recover_clip(wav, root, [bad], "bn", on_prefix=publish)
            self.assertEqual(order, [("decode", 2), ("publish", 2), ("decode", 1)])
            self.assertEqual(prefix, rows[:2])

    def test_live_run_keeps_ready_window_when_later_input_times_out(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            jobs = [(root / f"{i}.wav", root / f"{i}") for i in range(3)]
            ready_file = jobs[0][1].with_suffix(".json")
            incomplete = jobs[1][1].with_suffix(".json")
            script = (
                "import json, sys, time; from pathlib import Path; "
                "Path(sys.argv[1]).write_text(json.dumps({'transcription': []})); "
                "Path(sys.argv[2]).write_text('{'); time.sleep(60)"
            )
            progress = []
            result = watch_whisper_windows([sys.executable, "-c", script, str(ready_file), str(incomplete)],
                                          jobs, 1.5, progress.append)
            self.assertEqual(result, [{"transcription": []}, None, None])
            self.assertEqual(progress, [1])

    def test_recovery_emits_measured_counts_and_preserves_unfinished_ranges(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            wav = root / "full.wav"
            with wave.open(str(wav), "wb") as audio:
                audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                audio.writeframes(bytes(16000 * 2 * 16))
            bad = cue(0, 16000, "మారిని మారిని మారిని మారిని మారిని మారిని")
            events = []

            def decode(jobs, *args, on_window):
                """Announce one readable first window and leave the second unfinished."""
                self.assertEqual(len(jobs), 2)
                on_window(1)
                return [report("এখানে দেখুন"), None]

            with patch("voice_studio.speech.asr_recovery.ready", return_value=True), patch(
                "voice_studio.speech.asr_recovery.run_whisper", side_effect=decode,
            ):
                rows, diagnostics = recover_clip(wav, root, [bad], "bn", emit=events.append)
            self.assertEqual(rows, [cue(0, 8000, "এখানে দেখুন")])
            self.assertEqual(diagnostics["unresolved"], [{"startMs": 8000, "endMs": 16000}])
            counted = [event for event in events if "windowsDone" in event]
            self.assertEqual([(event["state"], event["windowsDone"], event["windowsTotal"])
                              for event in counted], [("running", 0, 2), ("running", 1, 2), ("partial", 1, 2)])
            self.assertEqual(diagnostics['status'], 'partial')
            self.assertEqual((diagnostics['windowsDone'], diagnostics['windowsTotal']), (1, 2))

    def test_failed_alternate_decode_is_not_a_completed_attempt(self):
        """A finished primary process cannot conceal a timed-out alternate-language retry."""
        from voice_studio.speech.asr_recovery import review_windows
        health = {}
        jobs = [(Path('input.wav'), Path('transcript'))]
        outputs = iter([[{'transcription': []}], []])
        with patch('voice_studio.speech.asr_recovery.decode_windows',
                   side_effect=lambda batch, *args: next(outputs) if batch else []):
            _, done = review_windows(jobs, [(0, 1000)], 'bn', Path('model.bin'), True, True,
                                     None, lambda event: None, health=health)
        self.assertEqual(done, 1)
        self.assertTrue(health['incomplete'])
