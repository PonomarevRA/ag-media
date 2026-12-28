"""Check live scheduling with no dependency on the executing machine or any recording."""
from dataclasses import replace
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, time
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from voice_studio import hardware_profile as profile, hardware_schedule as hardware
from voice_studio import model_manager, service_pool
from voice_studio.speech import recognition
from voice_studio.synthesis import resident
from voice_studio.vision import ocr_session, scene_ocr_reuse


class ScheduleTests(TestCase):
    """Use a synthetic qualified profile and independently adjustable headroom."""

    def setUp(self):
        """Keep all calibration and event files in an empty temporary location."""
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {"AG_MEDIA_PILOT": "1",
                                                "AG_MEMORY_BUDGET_DIR": str(self.folder),
                                                "AG_MEDIA_PILOT_HOME": str(self.folder)}, clear=True))
        self.tuning = profile.Tuning(True, True, True, 4096, 2048, 2, 4, 192)
        self.plan = model_manager.Plan(12, 32768, 8192, 4, True, True)
        self.identity = self.enterContext(patch.object(profile, "signature", return_value="first"))
        self.path = self.folder / profile.NAME
        profile.save(self.path, self.tuning, time())

    @skipUnless(os.name == "posix", "Resident services use private Unix sockets")
    def test_replacement_expiry_and_corruption(self):
        """No tuning may outlive changed assets, a changed profile or a failed sample."""
        self.assertEqual(profile.read(), self.tuning)
        self.identity.return_value = "second"
        self.assertIsNone(profile.read())
        for stamp in (time() - profile.MAX_AGE - 1, time() + 3600):
            profile.save(self.path, self.tuning, stamp)
            self.assertIsNone(profile.read())
        profile.save(self.path, self.tuning, time())
        data = json.loads(self.path.read_bytes())
        for key, bad in (("threads", True), ("cache", -1), ("ocr", 1), ("workers", 3), ("peak", 0)):
            changed = dict(data, tuning={**data["tuning"], key: bad})
            self.path.write_text(json.dumps(changed))
            self.assertIsNone(profile.read())
        for raw in ("{", "[]", "x"*4097):
            self.path.write_text(raw)
            self.assertIsNone(profile.read())

    def test_changing_resources(self):
        """Pressure sheds cache and optional residents. CPU saturation narrows concurrency."""
        full = hardware.choose(self.tuning, self.plan, 20000, 1)
        self.assertTrue(full.ocr and full.whisper and full.tts)
        self.assertEqual((full.workers, full.batch, full.cache, full.threads), (2, 12, 192, 4))
        weak = replace(self.plan, threads=2, vision_batch=1, resident_mib=512)
        low = hardware.choose(self.tuning, weak, 0, 4)
        self.assertFalse(low.ocr or low.whisper or low.tts)
        self.assertEqual((low.workers, low.batch, low.cache, low.threads), (1, 4, 32, 1))
        busy = hardware.choose(self.tuning, self.plan, 20000, 24)
        self.assertFalse(busy.ocr or busy.whisper)
        self.assertEqual((busy.workers, busy.threads), (1, 2))
        typical = hardware.choose(self.tuning, self.plan, 20000, 12.5)
        self.assertEqual(typical, full)
        self.assertEqual(hardware.choose(self.tuning, self.plan, 20000, 1), full)

    def test_shared_budget(self):
        """The manager counts a detached envelope, TTS retention and other live leases together."""
        manager = model_manager.ModelManager()
        self.enterContext(patch.object(manager, "plan", return_value=self.plan))
        self.enterContext(patch.object(hardware, "detached_reserve", return_value=4096))
        close = Mock()
        with manager.lease("tts", 2048, close, until_exit=True) as admitted:
            self.assertTrue(admitted)
            with manager.lease("other", 2049, close, until_exit=True) as denied:
                self.assertFalse(denied)
            with manager.lease("other", 2048, close, until_exit=True) as fits:
                self.assertTrue(fits)
            self.assertEqual(list(manager.entries), ["tts"])
        self.assertFalse(manager.entries)
        close.assert_not_called()

    def test_real_ocr_chunking(self):
        """Feed the scene session a pressure schedule and observe ordered native batches."""
        try:
            from voice_studio.vision import scene_ocr
        except ModuleNotFoundError as error:
            if error.name != "cv2":
                raise
            self.skipTest("Requires the local vision runtime")
        decision = hardware.choose(self.tuning, self.plan, 0, 0)
        paths = list(map(str, range(11)))
        with patch.object(hardware, "current", return_value=decision), ocr_session.scene_sessions():
            session = ocr_session.ACTIVE.get()
            self.assertIsNone(session.remote)
            with scene_ocr_reuse.scene_ocr_run(None, 0) as scope:
                self.assertEqual(scope.capacity, 32)
                self.assertEqual(scope.corrected.capacity, 32)
            with patch.object(session, "read", side_effect=lambda _, items, __: items) as read:
                result = scene_ocr.stream_crops(session, None, paths, monotonic() + 2)
            self.assertEqual(result, paths)
            self.assertEqual([len(call.args[1]) for call in read.call_args_list], [4, 4, 3])

    def test_asr_and_overrides(self):
        """Select the CPU queue only for a measured input contract without a lane override."""
        decision = hardware.choose(self.tuning, self.plan, 20000, 0)
        self.enterContext(patch.object(hardware, "current", return_value=decision))
        self.enterContext(patch.object(recognition, "ready", return_value=True))
        remote = self.enterContext(patch.object(recognition, "_resident_whisper", return_value="warm"))
        local = self.enterContext(patch.object(recognition, "_stock_whisper", return_value=["local"]))
        args = ([("audio", "out")], "hi", ["-sow", "-ml", "1"], recognition.MODEL, None, 600, 30)
        run = recognition.run_whisper.__wrapped__
        self.assertEqual(run(*args), ["warm"])
        with patch.dict(os.environ, AG_MEDIA_WHISPER_BATCH="0", AG_MEDIA_OCR_BATCH="0"):
            self.assertEqual(run(*args), ["local"])
            self.assertFalse(service_pool.enabled("ocr"))
        self.assertEqual(run(args[0], "auto", *args[2:]), ["local"])
        self.assertEqual(remote.call_count, 1)
        self.assertEqual(local.call_count, 2)

    @skipUnless(os.name == "posix", "Whisper uses a private Unix socket")
    def test_hardware_threads_override_standalone_profile(self):
        """Hold the scheduled width across CPU queue, CLI and fallback with two valid profiles."""
        from voice_studio import flow_whisper
        from voice_studio.speech import whisper_client

        self.enterContext(patch.object(recognition, "ready", return_value=True))
        self.enterContext(patch.object(recognition.MANAGER, "plan", return_value=self.plan))
        self.enterContext(patch.object(hardware, "available_mib", return_value=20000))
        self.enterContext(patch.object(hardware.os, "getloadavg", return_value=(1, 1, 1)))
        self.enterContext(patch.object(flow_whisper, "signature", return_value="qualified"))
        self.enterContext(patch.object(whisper_client, "LIBRARY", Path(__file__)))
        attempt = self.enterContext(patch.object(whisper_client, "attempt", return_value="warm"))
        cli = self.enterContext(patch.object(recognition, "run_analysis_process"))
        self.enterContext(patch.object(recognition, "read_whisper_output", return_value="local"))
        legacy = self.enterContext(patch.object(recognition, "_whisper_attempt", return_value=["tuned"]))
        event = self.enterContext(patch.object(recognition.inference_pilot, "event"))
        run = recognition.run_whisper.__wrapped__
        args = ([("clip.wav", "out")], "hi", flow_whisper.WORD_MODE, recognition.MODEL, None, 600, 30)
        self.assertEqual(run(*args), ["warm"])
        self.assertEqual(attempt.call_args.args[4], 4)

        # Exercise the legacy selector and profile schema without installing model assets.
        selected = dict(device="cpu", threads=8, exact=True, speedup=1.23, repeats=3)
        path = self.folder / "whisper-hi.json"
        path.write_text(json.dumps(dict(selected=selected, signature="qualified")))
        self.assertEqual(run(*args), ["warm"])
        self.assertEqual(attempt.call_args.args[4], 4)
        attempt.return_value = None
        for queue in (True, False):
            profile.save(self.path, replace(self.tuning, whisper=queue), time())
            self.assertEqual(run(*args), ["local"])
            command = cli.call_args.args[0]
            self.assertEqual(command[command.index("-t") + 1], "4")
        self.assertEqual(attempt.call_count, 3)
        self.assertEqual(attempt.call_args.args[4], 4)
        scheduled = [c.kwargs["threads"] for c in event.call_args_list if c.args[0] == "hardware_schedule"]
        self.assertEqual(scheduled, [4, 4, 4, 4])
        legacy.assert_not_called()

        # Explicit queue settings and absent profiles retain the previous Hindi policy.
        for requested in (2, 4, 6):
            self.assertEqual(run(*args[:4], requested, 600, 30), ["local"])
            command = cli.call_args.args[0]
            self.assertEqual(command[command.index("-t") + 1], str(requested))
        attempt.return_value = "warm"
        with patch.dict(os.environ, AG_MEDIA_WHISPER_BATCH="1"):
            self.assertEqual(run(*args), ["warm"])
            self.assertEqual(attempt.call_args.args[4], 8)
        self.path.unlink()
        self.assertEqual(run(*args), ["tuned"])
        self.assertIn("8", legacy.call_args.args[0])
        path.unlink()
        self.assertEqual(run(*args), ["local"])

    @skipUnless(os.name == "posix", "Private worker socket")
    def test_synthesis_pressure_and_override(self):
        """A warm request can turn cold without changing process-global settings."""
        worker = self.enterContext(patch.object(resident, "_WORKER"))
        worker.request.return_value = True
        full = hardware.choose(self.tuning, self.plan, 20000, 1)
        low = hardware.choose(self.tuning, self.plan, 0, 1)
        self.enterContext(patch.object(hardware, "current", side_effect=[full, low]))
        args = ("omnivoice", "python", "weights.safetensors")
        self.assertTrue(resident.try_generate(*args, {}, "{}", monotonic() + 10))
        self.assertEqual(worker.request.call_args.args[-1], self.tuning.charge)
        self.assertFalse(resident.try_generate(*args, {}, "{}", monotonic() + 10))
        self.assertFalse(resident.try_generate(*args, {"AG_MEDIA_RESIDENT_TTS": "0"}, "{}", monotonic() + 10))
        self.assertEqual(worker.evict_idle.call_count, 2)
        self.assertNotIn("AG_MEDIA_RESIDENT_TTS", os.environ)


@skipUnless((Path(__file__).resolve().parents[1] / "experiments/adaptive/calibrate_hardware.py").is_file(),
            "Requires private hardware calibration tools")
class QualificationTests(TestCase):
    """Reject noise and allow only configurations exercised in matched measurements."""

    def setUp(self):
        """Load the same offline checker as the command-line calibrator."""
        import sys
        folder = Path(__file__).resolve().parents[1] / "experiments/adaptive"
        with patch.object(sys, "path", [str(folder), *sys.path]):
            import calibrate_hardware
        self.calibrate = calibrate_hardware

    @staticmethod
    def series(total, analysis, tts, ocr, whisper):
        """Build three comparable synthetic runs with separate worker and tree costs."""
        row = dict(total=total, synthesis=tts, analysis=analysis, peakMiB=4096,
                   ocrMs=ocr, stages={"whisper": ["done", whisper]})
        trace = [dict(event="worker_memory", model="omnivoice", sampled_peak_mib=2000, charge_mib=2500),
                 dict(event="scene_ocr_bundle", workers=2)]
        for _ in range(3):
            trace.append(dict(event="scene_ocr_reuse", cacheEntries=100, priorBatch=0))
            trace.append(dict(event="whisper_batch", device="cpu", language="hi", words=True, threads=4))
        return {"runs": [dict(row) for _ in range(3)]}, trace, time()

    def test_warm_winners(self):
        """Combined admission needs speed and exactness in each affected modality."""
        control = self.series(40, 30, 10, 5000, 10000)
        speech = self.series(35, 30, 5, 5000, 10000)
        pair = self.series(30, 25, 5, 3900, 8000)
        faster = self.calibrate.qualify(control, pair, speech)
        self.assertTrue(faster.ocr and faster.whisper and faster.tts)
        slower_asr = self.series(30, 25, 5, 3900, 11000)
        choice = self.calibrate.qualify(control, slower_asr, speech)
        self.assertTrue(choice.tts)
        self.assertFalse(choice.ocr or choice.whisper)
        speech[0]["runs"][2]["total"] = 41
        self.assertFalse(self.calibrate.qualify(control, pair, speech).tts)

    def test_unsigned_and_stale_reports(self):
        """A previous short host prefix cannot silently replace a full runtime signature."""
        folder = Path(self.enterContext(TemporaryDirectory()))
        path = folder / "report.json"
        path.with_suffix(".events").touch()
        for body in ({}, {"hardwareSignature": "old"}):
            path.write_text(json.dumps(body))
            with self.assertRaisesRegex(ValueError, "runtime"):
                self.calibrate.load(path, "stock", None, "machine", "local")
        os.utime(path, (0, 0))
        with self.assertRaisesRegex(ValueError, "Re-run"):
            self.calibrate.load(path, "stock", None, "machine", "local")
