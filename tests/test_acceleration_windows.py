"""Ordered multi-lane inference and opt-in early visual state."""
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from voice_studio.vision import activity_window_pool as windows


class WindowTests(unittest.TestCase):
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
