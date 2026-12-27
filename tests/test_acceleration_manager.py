"""Manager admission, eviction and pressure tests without loading native models."""
import os
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from voice_studio import model_manager as m


class ManagerTests(unittest.TestCase):
    def setUp(self):
        """Hold host capabilities constant independent of the test computer."""
        self.manager = m.ModelManager()
        self.closed = []
        self.enterContext(patch.dict(os.environ, {"AG_MEDIA_PILOT":"1","AG_MEDIA_RESIDENT_MIB":"1000",
                                                 "AG_MEMORY_BUDGET_DIR":self.enterContext(TemporaryDirectory()),
                                                 "VOICE_VIDEO_PARALLEL":"1","AG_MEDIA_PILOT_DEVICE":"auto",
                                                 "AG_MEDIA_PILOT_IDLE_SECONDS":"90"},clear=True))
        self.enterContext(patch.object(m,"host_memory_mib",return_value=32768))
        self.enterContext(patch.object(m,"host_threads",return_value=16))
        self.free = self.enterContext(patch.object(m,"available_mib",return_value=16000))
        self.addCleanup(self.manager.close_idle)

    def use(self, name, size):
        """Represent one resident pipeline by a tracked close callback."""
        return self.manager.lease(name, size, lambda: self.closed.append(name))

    def test_inflight_never_reclaimed(self):
        """An active lease forces a single-use fallback if the other model cannot fit."""
        with self.use("a",800) as first, self.use("a",800) as second:
            self.assertTrue(first and second)
            with self.use("b",400) as allowed:
                self.assertFalse(allowed)
            self.manager.close_idle()
            self.assertFalse(self.closed)
        self.manager.close_idle()
        self.assertEqual(self.closed,["a"])

    def test_evict_oldest_only(self):
        """Idle eviction must spare the recently used model."""
        for name in ("a","b","a","c"):
            with self.use(name,450) as allowed:
                self.assertTrue(allowed)
        self.assertEqual(self.closed,["b"])

    def test_pressure_changes_plan(self):
        """Re-evaluate CPU, memory, overlap and GPU policy at runtime."""
        self.assertTrue(self.manager.plan().overlap)
        self.assertEqual(self.manager.plan().vision_batch,4)
        with self.use("a",400):
            pass
        self.free.return_value = 1500
        self.manager.sample_time = -10
        os.environ["VOICE_CPU_BUDGET"] = "2"
        plan = self.manager.plan()
        self.assertEqual((plan.threads,plan.vision_batch,plan.resident_mib),(2,1,0))
        self.assertFalse(plan.gpu or plan.overlap)
        with self.use("a",400) as allowed:
            self.assertFalse(allowed)
        self.assertEqual(self.closed,["a"])

    def test_disabled(self):
        """A non-pilot invocation admits no additional residency."""
        os.environ["AG_MEDIA_PILOT"] = "0"
        with self.use("a",1) as allowed:
            self.assertFalse(allowed)
