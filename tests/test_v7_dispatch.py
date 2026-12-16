"""Qualify preprocessing and Whisper routing without assuming a local GPU."""
from pathlib import Path
import os
import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from voice_studio.speech import recognition

try:
    import cv2
    import numpy as np
except ModuleNotFoundError:
    cv2 = None
else:
    from voice_studio import flow_gpu
    from voice_studio.vision.scene_objects import DetectorInputScratch, PIXEL_LUT, SIDE


class SimulatedCost:
    """Supply deterministic timing for an exact kernel or a corrupt result."""

    def __init__(self, cost, bad=False):
        """The reference always costs 100 units per call."""
        self.now = 0
        self.cost = cost
        self.bad = bad
        self.cpu = DetectorInputScratch()

    def prepare(self, *args, **kwargs):
        """The CPU result uses OpenCV's actual LUT and letterbox layout."""
        self.now += 100
        return self.cpu.prepare(*args, **kwargs)

    def apply(self, src, dest, lut, left, top):
        """Compute an independent NumPy reference, including the 114 padding."""
        self.now += self.cost
        dest[:] = lut[114, :, None, None]
        height, width = src.shape[:2]
        for channel in range(3):
            dest[channel, top:top+height, left:left+width] = lut[src[:, :, channel], channel]
        if self.bad:
            dest[0, 0, 0] += 1


@unittest.skipIf(cv2 is None, "Requires the vision runtime")
class RoutingTests(unittest.TestCase):
    """No performance shortcut may silently change model input or explicit CLI choices."""

    def test_performance_gate(self):
        """Only a consistently faster, exact kernel may replace the CPU path."""
        for cost, bad, reason in [(40, False, "faster"), (98, False, "cost"),
                                  (400, False, "cost"), (10, True, "mismatch")]:
            simulated = SimulatedCost(cost, bad)
            result = flow_gpu.probe(simulated, simulated, PIXEL_LUT, SIDE, clock=lambda: simulated.now)
            self.assertIsNone(simulated.cpu._blob)
            self.assertEqual(result["reason"], reason)
            self.assertEqual(result["approved"], reason == "faster")

    def test_revert_on_failure(self):
        """Return the caller's batch slot on mismatch and disable the broken lane."""
        src = np.full((7, 12, 3), 72, np.uint8)
        target = np.empty((3, SIDE, SIDE), np.float32)
        kernel = SimulatedCost(1, bad=True)
        scratch = flow_gpu.CheckedScratch(DetectorInputScratch(), PIXEL_LUT, SIDE, kernel)
        self.assertIs(scratch.prepare(src, 8, 6, target=target), target)
        self.assertIsNone(scratch.metal)
        self.assertIsNone(scratch._blob)
        self.assertIsNone(scratch.cpu._blob)
        np.testing.assert_array_equal(target, DetectorInputScratch().prepare(src, 8, 6)[0])

    def test_calibration_shared_once(self):
        """The decision survives detector forks, but tensor storage must remain private."""
        with (patch.dict(os.environ, AG_MEDIA_PILOT="1", AG_MEDIA_FLOW_METAL="auto",
                         AG_MEDIA_PILOT_DEVICE="auto"),
              patch.object(flow_gpu, "LIBRARY", Path(__file__)),
              patch.object(flow_gpu.sys, "platform", "darwin"),
              patch.object(flow_gpu, "Metal") as backend,
              patch.object(flow_gpu, "probe", return_value={"approved": True}) as probe,
              patch.object(flow_gpu, "_DECISIONS", {})):
            a, b = [flow_gpu.optional_scratch(DetectorInputScratch(), PIXEL_LUT, SIDE) for _ in range(2)]
            self.assertIsNot(a.blob, b.blob)
            self.assertIs(a.metal, b.metal)
            backend.assert_called_once()
            probe.assert_called_once()
            os.environ["AG_MEDIA_PILOT_DEVICE"] = "cpu"
            cpu = DetectorInputScratch()
            self.assertIs(flow_gpu.optional_scratch(cpu, PIXEL_LUT, SIDE), cpu)


class WhisperRoutingTests(unittest.TestCase):
    """Keep explicit user settings and reject incomplete experimental output."""

    def test_whisper_candidate(self):
        """Limit substitution to automatic language, known weights and the private binary."""
        from voice_studio.speech.whisper_assets import BASE_SHA256
        policy = recognition.inference_pilot
        with (TemporaryDirectory() as tmp, patch.object(policy, "ROOT", Path(tmp) / "Contents/Resources"),
              patch.object(policy, "digest", return_value=BASE_SHA256) as digest,
              patch.dict(os.environ, AG_MEDIA_PILOT="1", VOICE_WHISPER_CLI="", AG_WHISPER_REUSE="1")):
            binary = Path(tmp) / "Contents/Resources/bin" / ("reuse-whisper-cli.exe" if os.name == "nt" else "reuse-whisper-cli")
            binary.parent.mkdir(parents=True)
            choose = recognition._reuse_candidate
            self.assertIsNone(choose("auto", recognition.MODEL, []))
            binary.touch(mode=0o700)
            self.assertEqual(choose("auto", recognition.MODEL, []), binary)
            self.assertIsNone(choose("hi", recognition.MODEL, []))
            self.assertIsNone(choose("auto", recognition.MODEL, ["-nt"]))
            self.assertIsNone(choose("auto", recognition.SMALL_MODEL, []))
            with patch.dict(os.environ, VOICE_WHISPER_CLI="custom"):
                self.assertIsNone(choose("auto", recognition.MODEL, []))
            digest.return_value = "different"
            self.assertIsNone(choose("auto", recognition.MODEL, []))

    def test_malformed_language(self):
        """An invalid candidate must never publish even syntactically complete JSON."""
        calls = []
        good = {"result": {"language": "ru"}, "transcription": []}
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "clip"

            def respond(command, **kwargs):
                """Inspect the final path before writing each isolated trial."""
                self.assertFalse(output.with_suffix(".json").exists())
                calls.append(command[0])
                prefix = Path(command[command.index("-of") + 1])
                result = good if len(calls) == 2 else {"result": "bad", "transcription": []}
                prefix.with_suffix(".json").write_text(json.dumps(result))

            with (patch.object(recognition, "ready", return_value=True),
                  patch.object(recognition, "current_cli", return_value=Path("stock")),
                  patch.object(recognition, "_reuse_candidate", return_value=Path("trial")),
                  patch.object(recognition, "run_analysis_process", side_effect=respond)):
                result = recognition.run_whisper([(output.with_suffix(".wav"), output)],
                                                 "auto", [], None, 4, 30, 3)
            self.assertEqual(calls, ["trial", "stock"])
            self.assertEqual(result, [good])
            self.assertEqual(json.loads(output.with_suffix(".json").read_text()), good)
