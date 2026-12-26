"""Exercise feedback, pressure, child cleanup and legacy synthesis admission."""
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from voice_studio.core import synthesis_memory as memory
from voice_studio.core.worker_rss import resident_mib
from voice_studio.synthesis.worker_watchdog import run_worker


class FeedbackTests(TestCase):
    """Fix physical capacity and model size independently of the test host."""

    def setUp(self):
        """Make the plan fit at first and allow only one worker under pressure."""
        self.pool = memory._WorkerPool()
        self.enterContext(patch.object(memory, "_POOL", self.pool))
        self.layout = SimpleNamespace(minimum=100, full=400)
        self.enterContext(patch.object(memory.weight_plan, "calibrate", return_value=self.layout))
        self.enterContext(patch.object(memory.weight_plan, "weight_limit_mib", return_value=2048))
        self.enterContext(patch.object(memory.weight_plan, "runtime_reserve_mib", return_value=1024))
        self.sample = self.enterContext(patch.object(memory.weight_plan, "memory_sample", return_value=(4096, 2000)))
        self.env = dict(os.environ, AG_MEDIA_ADAPTIVE_MEMORY="1")

    def slot(self, name="f5", env=None):
        """Use the same file identity for every generation unless the model changes."""
        return memory.worker_slot(name, Path(__file__), self.env if env is None else env, 2)

    def test_peak_changes_only_matching_plan(self):
        """A past 1700 MiB peak makes the next 1600 MiB budget fit by staging 100 MiB."""
        with self.slot() as (env, _):
            self.assertEqual(env["AG_MEDIA_WEIGHT_MIB"], "400")
            for rss in [1700, 1000, None]:
                self.pool.sample(env.slot, rss)
            self.assertEqual(env.slot.charge, 1700)
        self.sample.return_value = (4096, 1600)
        with self.slot() as (env, _):
            self.assertEqual((env.slot.reserve, env.slot.amount), (1300, 300))
        with self.slot("omnivoice") as (env, _):
            self.assertEqual(env.slot.amount, 400)
        with self.slot(env={"AG_MEDIA_ADAPTIVE_MEMORY": "0"}) as (env, _):
            self.assertEqual(env.slot.amount, 400)
            self.assertFalse(memory.adaptive_worker(env))
        self.assertFalse(self.pool.active)

    def test_live_peaks_without_double_subtraction(self):
        """Physical free already reflects the first worker. Do not charge it a second time."""
        self.sample.return_value = (4096, 3000)
        with self.slot() as (first, _):
            self.pool.sample(first.slot, 1700)
            self.sample.return_value = (4096, 1300)
            with self.slot("omnivoice") as (second, _):
                self.assertEqual(second.slot.amount, 276)

    def test_eviction_and_missing_probe(self):
        """Reclaim only a registered idle process when the live budget blocks admission."""
        lease = self.slot()
        first, _ = lease.__enter__()
        with patch.object(memory, "resident_mib", return_value=None):
            def evict():
                """Simulate a successfully stopped resident releasing its actual reservation."""
                lease.__exit__(None, None, None)
                return True

            with memory.watch_worker(first, 1, evict):
                with self.slot() as (second, _):
                    self.assertEqual(second.slot.amount, 400)
                    self.assertEqual(len(self.pool.active), 1)
        self.assertFalse(self.pool.overhead)
        self.assertFalse(self.pool.active)

    def test_cache_bound_and_late_sample(self):
        """Changing checkpoint files must not accumulate metadata without bound."""
        for key in range(34):
            slot = self.pool.acquire((key,), self.layout, monotonic() + 1, True)
            self.pool.sample(slot, 1600)
            self.pool.release(slot)
            self.pool.sample(slot, 4000)
        self.assertEqual(len(self.pool.overhead), 32)
        self.assertNotIn((1,), self.pool.overhead)
        self.assertEqual(self.pool.overhead[(33,)], 1200)

    def test_real_child_and_watchdog(self):
        """Observe an actual child touching pages, then check the same path on timeout."""
        if resident_mib(os.getpid()) is None:
            self.skipTest("Host does not expose RSS")
        code = "import time; x=bytearray(48*1024*1024); print(len(x)); time.sleep(0.65)"
        command = [sys.executable, "-B", "-c", code]
        with self.slot() as (env, _):
            result = run_worker(command, model_name="probe", env=env, input="", text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=5)
            self.assertEqual(result.returncode, 0)
            self.assertEqual(int(result.stdout), 48 * 1024 * 1024)
            self.assertGreaterEqual(env.slot.peak, 48)
            self.assertIsNone(env.slot.evict_idle)
        with self.assertRaisesRegex(ValueError, "время синтеза"):
            with self.slot() as (env, _):
                run_worker(command, model_name="probe", env=env, input="", text=True,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=0.05)
        self.assertFalse(self.pool.active)

    def test_no_slot_for_unsupported_checkpoint(self):
        """Unsupported checkpoints must not acquire a fictitious reservation."""
        with memory.worker_slot("x", None, self.env, 2) as (env, _):
            self.assertIs(env, self.env)
            self.assertFalse(memory.adaptive_worker(env))
        self.assertIsNone(resident_mib(-1))
