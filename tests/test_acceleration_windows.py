"""Ordered multi-lane inference and opt-in early visual state."""
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from voice_studio.vision import activity_window_pool as windows


class WindowTests(unittest.TestCase):
    def test_lower_memory_reuses_two_original_lanes_and_retires_the_third(self):
        """Keep both session affinity and output order after the live budget falls."""
        from unittest.mock import Mock
        from voice_studio.vision import early_activity as early

        plan = list(range(7))
        workers = [SimpleNamespace(index=i, prepared=set(), close_child=Mock()) for i in range(3)]
        state = dict(done=Event(), cancel=Event(), taken=False, plan=plan, command=["asd"],
                     workers=workers, tasks=[], scene_requested=True)
        token = early.CURRENT.set(state)
        self.addCleanup(early.CURRENT.reset, token)

        def measure(window, worker):
            """Capture the actual lane used for each logical window."""
            workers[2].close_child.assert_called_once_with()
            return window, worker.index

        with patch.object(windows, "activity_lanes", return_value=2):
            pairs = list(windows.ordered_windows(plan, ["asd"], [], measure))
        self.assertEqual(pairs, list(enumerate([0, 1, 0, 0, 1, 1, 0])))
        self.assertFalse(state["cancel"].is_set())
        self.assertEqual(len(state["workers"]), 3)

    def test_tail_and_order(self):
        """Do not drop the last two reports of a three-lane stream."""
        with patch.object(windows,"activity_lanes",return_value=3):
            values = list(windows.ordered_windows(range(8), ["unused"], [], lambda window, worker: window))
        self.assertEqual(values,list(range(8)))

    def test_limits(self):
        """Disable extra sessions when CPU or memory are explicitly constrained."""
        from voice_studio.model_manager import MANAGER
        from voice_studio import inference_pilot
        limits = SimpleNamespace(threads=3, memory_mib=8192, resident_mib=1024, overlap=False)
        with patch.object(inference_pilot, "enabled", return_value=True), \
                patch.object(windows, "parallel_activity_windows",return_value=True), \
                patch.object(MANAGER,"plan",return_value=limits):
            self.assertEqual(windows.activity_lanes(9),1)

    def test_two_face_maps_are_not_interchangeable(self):
        """A different window span invalidates staged worker ownership."""
        from voice_studio.vision import early_activity as early
        state = dict(done=Event(),cancel=Event(),taken=False,plan=[(0,100)],command=["model"],
                     workers=[SimpleNamespace(prepared=set())],tasks=[])
        token = early.CURRENT.set(state)
        self.addCleanup(early.CURRENT.reset,token)
        self.assertIsNone(early.take_workers([(0,110)],["model"],1))
        self.assertTrue(state["cancel"].is_set())

    def test_claim_once(self):
        """A prepared set must have only one consumer."""
        from voice_studio.vision import early_activity as early
        state = dict(done=Event(),cancel=Event(),taken=False,plan=[1],command=["model"],
                     workers=[SimpleNamespace(prepared=set())],tasks=[])
        token = early.CURRENT.set(state)
        self.addCleanup(early.CURRENT.reset,token)
        self.assertIs(early.take_workers([1],["model"],1),state["workers"])
        self.assertIsNone(early.take_workers([1],["model"],1))
