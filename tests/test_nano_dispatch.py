"""Deterministic tests of automatic whole-detector selection and ordered replay."""
import os
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
else:
    from voice_studio.vision import nano_dispatch as dispatch

ENTRIES = [(None, False, .32)]


def result(score=.75):
    """Mimic one prepared view independently of its input storage."""
    return [[(object(), .32, [{"score": score}])]]


@skipUnless(cv2 is not None, "requires the vision runtime")
class SelectorTests(TestCase):
    """Inject reproducible latencies instead of asserting speed on a specific GPU."""

    def choose(self, total, gpu_ms, setup):
        """Replay warm-up and three complete paired measurements."""
        cpu = Mock(return_value=result())
        gpu = Mock(return_value=result())
        route = dispatch.Selector(cpu, gpu, total, setup)

        def run(lane, batch):
            """Return an artificial service time for each provider."""
            return lane(batch), 10 if lane is cpu else gpu_ms

        with patch.object(dispatch, "timed", run):
            for _ in range(4):
                route(ENTRIES)
        return route

    def test_break_even_and_margin(self):
        """Prefer CPU for cold short clips or when GPU is within five percent."""
        self.assertEqual(self.choose(1000, 4, 100).mode, "gpu")
        self.assertEqual(self.choose(10, 4, 100).reason, "startup")
        self.assertEqual(self.choose(1000, 9.6, 0).reason, "latency")

    def test_periodic_mismatch(self):
        """Discard the failed audit and never run this provider again for the scene."""
        route = self.choose(1000, 2, 0)
        route.gpu.return_value = result(.72)
        route.batches = 15
        self.assertIs(route(ENTRIES), route.cpu.return_value)
        self.assertEqual(route.reason, "mismatch")
        before = route.gpu.call_count
        route(ENTRIES)
        self.assertEqual(before, route.gpu.call_count)

    def test_device_failure_between_audits(self):
        """Recompute the current batch on a device failure even when forced."""
        cpu, gpu = Mock(return_value=result()), Mock(return_value=result())
        route = dispatch.Selector(cpu, gpu, 300, 1000, forced=True)
        route(ENTRIES)
        self.assertEqual(route.mode, "gpu")
        gpu.side_effect = RuntimeError("lost device")
        self.assertIs(route(ENTRIES), cpu.return_value)
        self.assertEqual(route.mode, "cpu")
        self.assertEqual(route.reason, "RuntimeError")

    def test_missing_provider_and_forced_cpu(self):
        """Respect the CPU override before initialization, including for forced runs."""
        with patch.dict(os.environ, AG_MEDIA_TEMPORAL="full-gpu", AG_MEDIA_PILOT_DEVICE="cpu"):
            self.assertIsNone(dispatch.open_lane(None, 4, 8, 100))
        with patch.dict(os.environ, AG_MEDIA_TEMPORAL="full-gpu"), patch.object(
                dispatch, "requested", return_value=True), patch.object(
                dispatch, "BatchedGPU", side_effect=ImportError("optional dependency")):
            self.assertIsNone(dispatch.open_lane(None, 4, 8, 100))

    def test_packed_tail(self):
        """Keep frame indices and thresholds stable through skipped and partial batches."""
        model = Mock()
        model.fork.return_value.decode_view.side_effect = lambda heads, *_args, **kwargs: [int(heads[0][0])]
        with patch("voice_studio.vision.nano_gpu.NanoGPU") as factory:
            factory.return_value.heads.side_effect = [[np.array([3, 4])], [np.array([5])]]
            lane = dispatch.BatchedGPU(model, 2, 2)
        try:
            image = np.zeros((100, 100, 3), np.uint8)
            batch = [(image, False, minimum) for minimum in (.32, None, .21, .32)]
            self.assertEqual(dispatch.detections(lane(batch)), [[(.32, [3])], [], [(.21, [4])], [(.32, [5])]])
            self.assertEqual(lane.calls, 2)
        finally:
            lane.close()


@skipUnless(cv2 is not None, "requires the vision runtime")
class CooldownTests(TestCase):
    """A cached slow measurement only suppresses a comparable cold probe."""

    def test_scope_expiry_and_corruption(self):
        """Retry calibration after a model change, a larger clip, corruption or expiry."""
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from voice_studio.vision import nano_cooldown as hints
        with TemporaryDirectory() as temp, patch.dict(os.environ, AG_MEDIA_PILOT_HOME=temp):
            with patch.object(hints, "time", return_value=1000):
                hints.save(["host", "model"], 300)
                self.assertTrue(hints.cooling(["host", "model"], 200))
                self.assertFalse(hints.cooling(["host", "other"], 200))
                self.assertFalse(hints.cooling(["host", "model"], 500))
            with patch.object(hints, "time", return_value=1901):
                self.assertFalse(hints.cooling(["host", "model"], 200))
            Path(temp, "nano-cooldown.json").write_text("bad")
            self.assertFalse(hints.cooling(["host", "model"], 200))

    def test_skips_provider_only_for_auto(self):
        """Never add Torch startup to a cached negative decision or block a forced probe."""
        from voice_studio.vision import nano_cooldown as hints
        with patch.dict(os.environ, AG_MEDIA_TEMPORAL="full-auto"), patch.object(
                dispatch, "requested", return_value=True), patch.object(
                hints, "signature", return_value=[1]), patch.object(
                hints, "cooling", return_value=True), patch.object(dispatch, "BatchedGPU") as factory:
            self.assertIsNone(dispatch.open_lane(None, 4, 8, 200))
            factory.assert_not_called()
            with patch.dict(os.environ, AG_MEDIA_TEMPORAL="full-gpu"):
                lane = dispatch.open_lane(None, 4, 8, 200)
                self.assertTrue(lane.forced)
                lane.cpu.close()
                factory.assert_called_once()
