"""Bound concurrent speech, visual workers and speculative CPU jobs per upload."""
from concurrent.futures import Future, ThreadPoolExecutor
import os
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from voice_studio import model_manager, overlap_schedule as schedule, runtime_policy, stream_resources
from voice_studio.vision import early_activity


class Overlap(unittest.TestCase):
    """Provide controlled host budgets and real task and cancellation signals."""

    def setUp(self):
        """Isolate the policy from the launcher's environment and the real model registry."""
        env = dict(AG_MEDIA_PILOT="1", AG_DAG_BALANCE="1", AG_DAG_KEEP_PREPARED="1",
                   AG_DAG_RSS_MIB="4608", AG_MEDIA_FLOW_SCHEDULE="1", VOICE_VIDEO_PARALLEL="1",
                   AG_MEDIA_ASR_BUDGET="1", AG_MEDIA_ACTIVITY_LANES="3", VOICE_CPU_BUDGET="14")
        self.enterContext(patch.dict(os.environ, env))
        self.budget = SimpleNamespace(threads=14, resident_mib=8192, overlap=True)
        self.enterContext(patch.object(model_manager.MANAGER, "plan", return_value=self.budget))
        self.tasks = [Future() for _ in range(3)]
        self.state = dict(tasks=self.tasks, speech_done=Event(), cancel=Event(), done=Event(),
                          scene_requested=True, speech_width=2)
        token = early_activity.CURRENT.set(self.state)
        self.addCleanup(early_activity.CURRENT.reset, token)

    def test_speech(self):
        """The default Small width yields to active face workers without widening smaller widths."""
        self.assertEqual(6, schedule.speech_threads(8))
        self.assertEqual(3, schedule.speech_threads(3))
        self.state["taken"] = True
        self.assertEqual(8, schedule.speech_threads(8))

    def test_two_step_release(self):
        """Only the first optional pass can start after one face worker finishes during ASR."""
        self.assertEqual(0, schedule.capacity(self.state, self.tasks, True).proposals)
        self.tasks[0].set_result(None)
        self.assertEqual(1, schedule.capacity(self.state, self.tasks, True).proposals)
        self.assertTrue(schedule.admit(self.state, 0, "earlyUi"))
        self.state["speech_done"].set()
        self.assertTrue(schedule.admit(self.state, 1, "earlyObjects"))

    def test_wakeup(self):
        """Simulate the Whisper callback during a cancellation-aware wait."""
        with patch.object(self.state["cancel"], "wait",
                          side_effect=lambda delay: self.state["speech_done"].set()) as wait:
            self.assertTrue(schedule.admit(self.state, 0, "earlyUi"))
            wait.assert_called_once()

    def test_finished_or_cancelled(self):
        """A late proposal must not run on the foreground path."""
        self.state["cancel"].set()
        self.assertFalse(schedule.admit(self.state, 0, "earlyUi"))
        self.state["cancel"].clear()
        for task in self.tasks:
            task.set_result(None)
        self.assertFalse(schedule.admit(self.state, 1, "earlyObjects"))

    def test_opt_out(self):
        """Respect both the pilot switch and the separate ASR opt-out."""
        for name in ("AG_DAG_BALANCE", "AG_MEDIA_PILOT", "AG_MEDIA_ASR_BUDGET"):
            with patch.dict(os.environ, {name: "0"}):
                self.assertEqual(8, schedule.speech_threads(8))

    def test_private_signal(self):
        """Speech completion must be scoped to a single upload."""
        with runtime_policy.profile(0, "auto", {}) as run:
            runtime_policy.speech_signal().set()
            self.assertTrue(run.speech_done.is_set())
            with runtime_policy.profile(1, "auto", {}):
                self.assertFalse(runtime_policy.speech_signal().is_set())
            self.assertTrue(runtime_policy.speech_signal().is_set())

    def test_split_consumers(self):
        """Outline history and panel samples see the original order and filtering."""
        from voice_studio.vision.scene.streaming import ScreenLane

        activity, screens = Mock(), Mock()
        with ThreadPoolExecutor(1) as main, ThreadPoolExecutor(1) as worker:
            lane = ScreenLane(main, worker)
            for i in range(9):
                lane.submit(activity, screens, i, None, {"ocr": i % 2, "changeOnly": i == 3}, [])
                self.assertLessEqual(len(lane.pending), 2)
                self.assertEqual(len(lane.pending), len(lane.regions))
            lane.finish()
            self.assertFalse(lane.regions)
        self.assertEqual([1, 3, 5, 7], [call.args[0] for call in screens.sample.call_args_list])
        self.assertEqual([i for i in range(9) if i != 3],
                         [call.args[0] for call in activity.add.call_args_list])

    def test_split_error(self):
        """Failure in a parallel contour calculation cannot produce a partial successful report."""
        from voice_studio.vision.scene.streaming import ScreenLane

        activity = Mock()
        activity.add.side_effect = ValueError("invalid frame")
        with ThreadPoolExecutor(1) as main, ThreadPoolExecutor(1) as worker:
            lane = ScreenLane(main, worker)
            lane.submit(activity, Mock(), 0, None, {"ocr": True}, [])
            with self.assertRaises(ValueError):
                lane.finish()

    def test_retention(self):
        """Reject hot, missing or excess sessions and respect explicit lane ceilings."""
        from voice_studio.core import memory_budget

        workers = [SimpleNamespace(env={"MallocLargeCache": "0"}, prepared={1}) for _ in range(3)]
        self.state["workers"] = workers
        with patch.object(stream_resources.sys, "platform", "darwin"), \
             patch.object(stream_resources.host_limits, "slots", return_value=14), \
             patch.object(model_manager, "available_mib", return_value=8192), \
             patch.object(memory_budget, "available_mib", return_value=3072):
            self.assertTrue(stream_resources.keep_prepared(self.state, 4608, 2))
            self.assertFalse(stream_resources.keep_prepared(self.state, 3072, 3))
            self.assertFalse(stream_resources.keep_prepared(self.state, 4608, 1))
            with patch.dict(os.environ, AG_MEDIA_ACTIVITY_LANES="2"):
                self.assertFalse(stream_resources.keep_prepared(self.state, 4608, 2))
            workers[0].env.clear()
            self.assertFalse(stream_resources.keep_prepared(self.state, 4608, 3))
