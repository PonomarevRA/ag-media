"""Exercise Light-ASD scheduling without requiring an accelerator or optional PyTorch wheels."""
from contextlib import nullcontext
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from voice_studio.workers import asd_routing as routing


class DeviceRoutingTests(unittest.TestCase):
    """Model one serial worker and a second process sharing the same calibration home."""

    def setUp(self):
        """Expose a fake qualified adapter and isolate the real interprocess lock."""
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, AG_MEDIA_PILOT="1", AG_MEDIA_PILOT_HOME=str(self.root),
                                     AG_MEDIA_ASD_DEVICE="auto", AG_MEDIA_PILOT_DEVICE="auto"))
        self.events = self.enterContext(patch.object(routing.policy, "event"))
        self.plan = self.enterContext(patch.object(routing.MANAGER, "plan", return_value=Mock(gpu=True)))
        self.compute = Mock(FAILURES=(OSError, RuntimeError, ValueError))
        self.compute.calibrated.return_value = "cuda:1-hybrid"
        self.compute.adapter.return_value = "cuda:1"
        self.compute.resident.return_value = Mock(failed=False)
        self.compute.torch.inference_mode.side_effect = lambda enabled: nullcontext()
        self.compute.attempt.return_value = [0.5]

    def route(self):
        """Resolve a window over a synthetic checkpoint."""
        return routing.WindowRoute(self.compute, "model", "head", "weights")

    def test_pressure_and_recovery(self):
        """A changing memory budget controls each call, including after model initialization."""
        route = self.route()
        self.plan.return_value.gpu = False
        self.assertIsNone(route.attempt(None, None))
        self.events.assert_called_with("asd_route", device="cpu", reason="budget")
        self.compute.resident.assert_not_called()
        self.plan.return_value.gpu = True
        self.assertEqual(route.attempt(None, None), [0.5])
        self.compute.resident.assert_called_once_with("model", "head", "cuda:1", "fp32", True)
        self.plan.return_value.gpu = False
        self.assertIsNone(route.attempt(None, None))
        self.compute.attempt.assert_called_once()

    def test_busy_other_process(self):
        """A peer with the same index causes immediate CPU fallback until its handle closes."""
        route = self.route()
        slot = self.root / "asd-slots" / "cuda-1"
        slot.mkdir(parents=True)
        cmd = ("import sys\nfrom voice_studio.core.workspace_lock import workspace_lock\n"
               "with workspace_lock(sys.argv[1]):\n print('locked', flush=True)\n sys.stdin.readline()")
        env = dict(os.environ, PYTHONPATH=str(Path(routing.__file__).resolve().parents[2]))
        with subprocess.Popen([sys.executable, "-B", "-c", cmd, str(slot)], env=env,
                              stdout=subprocess.PIPE, stdin=subprocess.PIPE, text=True) as peer:
            try:
                self.assertEqual(peer.stdout.readline().strip(), "locked")
                self.assertIsNone(route.attempt(None, None))
                self.events.assert_called_with("asd_route", device="cpu", reason="busy")
                self.compute.resident.assert_not_called()
                self.compute.adapter.return_value = "cuda:0"
                self.assertEqual(self.route().attempt(None, None), [0.5])
            finally:
                peer.communicate("\n", timeout=10)
        self.assertEqual(route.attempt(None, None), [0.5])

    def test_unavailable_profile_and_disable(self):
        """Do not reserve devices on missing hardware, CPU configuration or unapproved calibration."""
        self.compute.adapter.return_value = None
        self.assertIsNone(self.route().attempt(None, None))
        self.events.assert_called_with("asd_route", device="cpu", reason="unavailable")
        with patch.dict(os.environ, AG_MEDIA_PILOT_DEVICE="cpu"):
            self.assertIsNone(self.route().attempt(None, None))
        with patch.dict(os.environ, AG_MEDIA_ASD_DEVICE="cpu"):
            self.assertIsNone(self.route().attempt(None, None))
        self.compute.calibrated.return_value = "cpu"
        self.assertIsNone(self.route().attempt(None, None))
        self.compute.resident.assert_not_called()
        self.compute.adapter.assert_called_once()
        self.assertFalse((self.root / "asd-slots").exists())

    def test_cpu_shared(self):
        """A CPU approval never promotes a GPU even when the machine has ample headroom."""
        self.compute.calibrated.return_value = "cpu-shared"
        self.assertEqual(self.route().attempt(None, None), [0.5])
        self.compute.resident.assert_called_once_with("model", "head", "cpu", "fp32", False)
        self.plan.assert_not_called()
        self.compute.adapter.assert_not_called()

    def test_device_failure(self):
        """The next track reuses the CPU path, and a subsequent window can acquire the slot."""
        self.compute.attempt.return_value = None
        route = self.route()
        self.assertIsNone(route.attempt(None, None))
        self.assertIsNone(route.attempt(None, None))
        self.compute.attempt.assert_called_once()
        self.compute.attempt.return_value = [0.7]
        self.assertEqual(self.route().attempt(None, None), [0.7])

    def test_driver_and_storage_errors(self):
        """An initialization exception or unwritable profile directory leaves CPU retry available."""
        self.compute.resident.side_effect = RuntimeError
        self.assertIsNone(self.route().attempt(None, None))
        self.compute.resident.side_effect = None
        with patch.object(Path, "mkdir", side_effect=OSError):
            self.assertIsNone(self.route().attempt(None, None))
        self.assertEqual(self.route().attempt(None, None), [0.5])

    def test_cpu_shared_failure(self):
        """A failed shared scorer disables retries for the remainder of the window."""
        self.compute.calibrated.return_value = "cpu-shared"
        self.compute.attempt.return_value = None
        route = self.route()
        self.assertIsNone(route.attempt(None, None))
        self.assertIsNone(route.attempt(None, None))
        self.compute.attempt.assert_called_once()
        self.events.assert_called_with("asd_route", device="cpu", reason="cpu-shared-failed")

    def test_explicit_experiment(self):
        """Keep the worker's existing experimental device and precision validation path."""
        with patch.dict(os.environ, AG_MEDIA_ASD_DEVICE="metal-hybrid"):
            self.compute.adapter.return_value = "mps"
            self.assertEqual(self.route().attempt(None, None), [0.5])
        self.compute.select.assert_called_once_with("model", "head", "weights")
        self.compute.calibrated.assert_not_called()
        self.events.assert_called_with("asd_route", device="mps", reason="override")
