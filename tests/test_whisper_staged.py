"""Keep the optional Whisper weight loader isolated from eager fallback and unverified data."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

from voice_studio.core.analysis_cancel import analysis_cancellation, AnalysisCancelled
from voice_studio.speech import recognition, whisper_staged


class StagedWhisperTests(unittest.TestCase):
    """Exercise the real dispatch and publication logic with small isolated stand-ins."""

    def setUp(self):
        """Install only a local mock of the approved executable and checkpoint."""
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.job = (self.root / "in.wav", self.root / "out")
        self.model = self.root / "ggml-base.bin"
        data = b"test model"
        self.model.write_bytes(data)
        self.enterContext(patch.dict(whisper_staged.CHECKPOINTS, {
            self.model.name: (len(data), hashlib.sha256(data).hexdigest()),
        }))
        self.binary = self.root / ("staged-whisper-cli.exe" if os.name == "nt" else "staged-whisper-cli")
        self.binary.touch(mode=0o700)
        self.enterContext(patch.dict(os.environ, AG_MEDIA_PILOT="1", AG_MEDIA_WHISPER_STAGED="1",
                                     VOICE_WHISPER_CLI="", AG_MEDIA_WHISPER_BATCH="1", AG_MEDIA_PILOT_EVENTS=""))
        self.enterContext(patch.object(recognition.inference_pilot, "accelerator_dir", return_value=self.root))
        self.stock = self.enterContext(patch.object(recognition, "_stock_whisper"))
        self.resident = self.enterContext(patch.object(recognition, "_resident_whisper"))
        self.launch = self.enterContext(patch.object(recognition, "run_analysis_process"))
        self.result = {"result": {"language": "ru"},
                       "transcription": [{"text": "test", "offsets": {"from": 0, "to": 100}}]}

    def invoke(self, *, jobs=None, options=None, timeout=600, on_window=None):
        """Enter the built-in provider after mod routing."""
        return recognition.run_whisper.__wrapped__([self.job] if jobs is None else jobs, "ru", options or [],
                                                   self.model, 4, timeout, 2, on_window=on_window)

    def write_trial(self, command, **kwargs):
        """Write a provisional CLI result to the supplied job prefix."""
        self.assertEqual(command[0], str(self.binary))
        self.assertIn("-ng", command)
        prefix = Path(command[command.index("-of") + 1])
        prefix.with_suffix(".json").write_text(json.dumps(self.result))

    def test_opt_in_precedes_batch_and_validates_language(self):
        """Publish only a validated native result, even when resident processing is enabled."""
        self.launch.side_effect = self.write_trial
        self.assertEqual(self.invoke(options=["-sow", "-ml", "1"]), [self.result])
        self.assertEqual(json.loads((self.root / "out.json").read_text()), self.result)
        self.launch.assert_called_once()
        self.stock.assert_not_called()
        self.resident.assert_not_called()
        self.assertFalse(recognition.LOCK.locked())

    def test_staged_language_probe(self):
        """The auxiliary language probe must not start a full-model subprocess either."""
        self.launch.side_effect = self.write_trial
        with patch.object(recognition, "ready", return_value=True):
            self.assertEqual(recognition.detect_whisper_language(*self.job, model=self.model), "ru")
        self.assertIn("-dl", self.launch.call_args.args[0])

    def test_default_behavior(self):
        """Disabling staging leaves resident routing untouched."""
        self.resident.return_value = self.result
        with patch.dict(os.environ, AG_MEDIA_WHISPER_STAGED="0", AG_MEDIA_WHISPER_DEVICE="cpu"), \
                patch.object(recognition, "ready", return_value=True):
            self.assertEqual(self.invoke(), [self.result])
        self.resident.assert_called_once()
        self.launch.assert_not_called()

    def test_incompatible_configuration(self):
        """A rejected operation must not silently fall through to another backend."""
        for kwargs in ({"jobs": [self.job] * 2}, {"options": ["-tr"]}, {"timeout": None}, {"on_window": print}):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, "Поэтапная"):
                self.invoke(**kwargs)
        for change in ({"VOICE_WHISPER_CLI": "custom"}, {"AG_MEDIA_PILOT": "0"}):
            with patch.dict(os.environ, change), self.assertRaisesRegex(ValueError, "Поэтапная"):
                self.invoke()
        self.binary.unlink()
        with self.assertRaisesRegex(ValueError, "staged-whisper-cli"):
            self.invoke()
        self.launch.assert_not_called()
        self.stock.assert_not_called()
        self.resident.assert_not_called()

    def test_replaced_checkpoint(self):
        """Detect a same-size mutation after a successful digest and a malformed model."""
        self.assertEqual(whisper_staged.binary(self.model), self.binary)
        for data in (b"fake model", b"broken"):
            self.model.write_bytes(data)
            with self.assertRaisesRegex(ValueError, "контрольная сумма"):
                self.invoke()
        self.model = self.model.with_name("anything.gguf")
        with self.assertRaisesRegex(ValueError, "проверенный файл"):
            self.invoke()
        self.launch.assert_not_called()
        self.stock.assert_not_called()
        self.resident.assert_not_called()

    def test_invalid_reply_failure_and_timeout(self):
        """Keep pre-existing JSON and never retry an invalid, failed or expired worker."""
        output = self.root / "out.json"
        output.write_bytes(b"previous")
        self.result["result"]["language"] = "en"
        for failure in (self.write_trial, subprocess.CalledProcessError(3, "stage"),
                        subprocess.TimeoutExpired("stage", 1)):
            self.launch.reset_mock()
            self.launch.side_effect = failure
            with self.assertRaisesRegex(ValueError, "Поэтапная"):
                self.invoke()
            self.launch.assert_called_once()
            self.assertEqual(output.read_bytes(), b"previous")
            self.assertFalse(recognition.LOCK.locked())
        self.stock.assert_not_called()
        self.resident.assert_not_called()

    def test_cancellation(self):
        """Preserve the cancellation exception and release the lock without publication."""
        stop = Event()

        def cancel(command, **kwargs):
            """Request cancellation after valid JSON reaches the private directory."""
            self.write_trial(command, **kwargs)
            stop.set()

        self.launch.side_effect = cancel
        with analysis_cancellation(stop), self.assertRaises(AnalysisCancelled):
            self.invoke()
        self.assertFalse((self.root / "out.json").exists())
        self.assertFalse(recognition.LOCK.locked())
        self.stock.assert_not_called()
        self.resident.assert_not_called()


class StagedEvidenceTests(unittest.TestCase):
    """Check the recorded real runs independently of the mocked routing tests."""

    def test_four_checkpoint_pairs_and_reloads(self):
        """All pairs must preserve timed output and show a single smaller weight buffer."""
        fixture = Path(__file__).parent / "fixtures/whisper-staged.json"
        results = json.loads(fixture.read_text())
        names = {Path(name).stem for name in whisper_staged.CHECKPOINTS}
        self.assertEqual(set(results), names | {"base-long", "base-auto"})
        for key, case in results.items():
            model = key + ".bin" if key in names else "ggml-base.bin"
            self.assertEqual(case["metadata"]["model"], whisper_staged.CHECKPOINTS[model][1])
            if key in names:
                self.assertEqual([pair["order"] for pair in case["pairs"]],
                                 [["control", "staged"], ["staged", "control"]])
            else:
                self.assertEqual(len(case["pairs"]), 1)
            for pair in case["pairs"]:
                before, after = pair["runs"]["control"], pair["runs"]["staged"]
                self.assertTrue(pair["exact"])
                self.assertEqual(before["timed_sha256"], after["timed_sha256"])
                self.assertGreater(after["rows"], 0)
                self.assertEqual(after["windows"], 1 if key in names else 2)
                encoder, decoder = after["encoder_bytes"], after["decoder_bytes"]
                self.assertLessEqual(max(encoder, decoder), after["buffer_bytes"])
                self.assertLess(after["buffer_bytes"], encoder + decoder)
                self.assertLess(after["peak_rss_bytes"], before["peak_rss_bytes"])
