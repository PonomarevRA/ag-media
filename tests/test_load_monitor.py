"""Check scheduling effects using fake telemetry and real window-level locking."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
import os
from threading import Event
import unittest
from unittest.mock import patch

from voice_studio import load_monitor as monitor
from voice_studio.core.analysis_cancel import AnalysisCancelled, analysis_cancellation
from voice_studio.mod_runtime import submit_with_context
from voice_studio.model_manager import ModelManager
from voice_studio.speech.recognition import recovery_workers


class LoadTests(unittest.TestCase):
    def setUp(self):
        """Simulate enough hardware for every existing fan-out."""
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(os.environ, dict(AG_MEDIA_PILOT="1", AG_MEDIA_SUSTAINED="1",
                                                       VOICE_RESOURCE_PROFILE="throughput"), clear=True))
        self.rss = stack.enter_context(patch.object(monitor, "tree_mib", return_value=1200))
        self.thermal = stack.enter_context(patch.object(monitor, "thermal_state", return_value="nominal"))
        stack.enter_context(patch.object(monitor, "host_memory_mib", return_value=8192))

    def test_cap_is_lower_bound_of_existing_targets(self):
        """Never inflate requested budgets."""
        self.assertEqual(monitor.target_mib(), 4096)
        with patch.dict(os.environ, VOICE_MEMORY_MIB="4096", AG_DAG_RSS_MIB="3000"):
            self.assertEqual(monitor.target_mib(), 2048)
        with patch.dict(os.environ, AG_MEMORY_BUDGET_MIB="2450", AG_MEDIA_RSS_TARGET_MIB="4096"):
            self.assertEqual(monitor.target_mib(), 2450)

    def test_runtime_pressure(self):
        """Suppress speculative work and a second recovery CLI for the same request."""
        jobs = [None] * 7
        with (patch("voice_studio.model_manager.host_threads", return_value=14),
              patch("voice_studio.model_manager.host_memory_mib", return_value=49152),
              patch("voice_studio.model_manager.available_mib", return_value=14000),
              patch("voice_studio.model_manager.memory_budget.available_mib", return_value=14000),
              patch("voice_studio.core.media_resources.host_threads", return_value=14),
              patch("voice_studio.core.media_resources.host_memory_mib", return_value=49152),
              monitor.observe_load(True)):
            manager = ModelManager()
            self.assertTrue(manager.plan().overlap)
            self.assertEqual(recovery_workers(jobs, 4), 2)
            self.rss.return_value = 4090
            monitor.CURRENT.get().sample()
            self.assertFalse(manager.plan().overlap)
            self.assertEqual(manager.plan().vision_batch, 1)
            self.assertEqual(recovery_workers(jobs, 4), 1)
        self.assertIsNone(monitor.CURRENT.get())

    def test_disabled_and_nested(self):
        """Skip audio and disabled sessions. Clean up once even on exceptions."""
        with patch.dict(os.environ, AG_MEDIA_USE_CONTAINER="0"), monitor.observe_load(True):
            self.assertIsNone(monitor.CURRENT.get())
        with monitor.observe_load(False):
            self.assertIsNone(monitor.CURRENT.get())
        with self.assertRaises(ValueError), monitor.observe_load(True):
            load = monitor.CURRENT.get()
            with monitor.observe_load(True):
                self.assertIs(monitor.CURRENT.get(), load)
            raise ValueError
        self.assertTrue(load.stop.is_set())
        self.assertIsNone(monitor.CURRENT.get())

    def test_drain_and_cancel(self):
        """A shrink drains the earlier window and cancellation cannot leak a permit."""
        waiting = Event()
        stopped = Event()

        def pending():
            """Block behind the first window until the upload stops."""
            with analysis_cancellation(stopped):
                waiting.set()
                with gate:
                    self.fail("new work admitted over the limit")

        with monitor.observe_load(True), ThreadPoolExecutor(1) as pool:
            gate = monitor.ScoringGate(2)
            with gate:
                load = monitor.CURRENT.get()
                load.current = replace(load.current, slots=1)
                future = submit_with_context(pool, pending)
                self.assertTrue(waiting.wait(1))
                stopped.set()
                with self.assertRaises(AnalysisCancelled):
                    future.result(timeout=2)
            self.assertEqual(gate.active, 0)
