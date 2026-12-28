"""Exercise admission, ownership and bounded parallelism without model weights."""
from contextlib import contextmanager
import os
from threading import Event, Lock
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from voice_studio import media_dispatch as dispatch
from voice_studio.core import memory_budget
from voice_studio.vision import activity_window_pool as pool, early_activity as early


@contextmanager
def upload(backend="ag-container-open", stamps=(0, 0, 1)):
    """Simulate a coordinator response while running the real admission logic."""
    limits = SimpleNamespace(overlap=True, threads=14, resident_mib=6100, gpu=True)
    with patch.dict(os.environ, AG_MEDIA_DAG="1"), patch.object(dispatch.flow_schedule, "enabled", return_value=True), \
            patch.object(dispatch.MANAGER, "plan", return_value=limits), \
            patch.object(dispatch.PLANNER, "plan", return_value=(stamps, backend)), dispatch.dispatch_upload(True):
        dispatch.admit_group("speech-scene", [([1, 10, 0], 1), ([2, 20, 0], 1)])
        yield


class OpenSceneTests(unittest.TestCase):
    def setUp(self):
        """Use three unique owner sessions for the windows of one prepared upload."""
        self.plan = [(i, i + 1, i, i + 1) for i in range(7)]
        self.workers = []
        for i in range(3):
            keys = {("src", "mp4", a, b, True) for _, _, a, b in self.plan[i::3]}
            self.workers.append(SimpleNamespace(index=i, prepared=keys, close_child=Mock()))
        self.enterContext(patch.dict(os.environ, {"AG_MEDIA_ACTIVITY_LANES": "3", "AG_DAG_KEEP_PREPARED": "1"}))
        os.environ.pop("AG_DAG_RSS_MIB", None)

    def test_only_admitted_container_uploads_opt_in(self):
        """Fallback, serial decisions and nested uploads cannot inherit the permission."""
        with upload():
            self.assertTrue(dispatch.container_scene_admitted())
            with upload("local"):
                self.assertFalse(dispatch.container_scene_admitted())
            with upload(stamps=(0, 1, 2)):
                self.assertFalse(dispatch.container_scene_admitted())
            with dispatch.dispatch_upload(False):
                self.assertFalse(dispatch.container_scene_admitted())
            self.assertTrue(dispatch.container_scene_admitted())
        self.assertFalse(dispatch.container_scene_admitted())

    def test_resident_and_cached_admission(self):
        """Keep local SDK and public scheduling consistent, including cache hits."""
        for backend in ("ag-container-open-cache", "ag-container-resident", "ag-container-resident-cache"):
            with self.subTest(backend=backend), upload(backend):
                self.assertTrue(dispatch.container_scene_admitted())
            with self.subTest(serial=backend), upload(backend, stamps=(0, 1, 2)):
                self.assertFalse(dispatch.container_scene_admitted())
        for backend in ("ag-container-docker", "local-fallback", "budget"):
            with self.subTest(fallback=backend), upload(backend):
                self.assertFalse(dispatch.container_scene_admitted())

    def test_reject_missing_scan_or_memory(self):
        """Retire the spare child under pressure and on incomplete preprocessing."""
        with upload(), patch.object(memory_budget, "available_mib", return_value=32) as free:
            self.assertFalse(early.retain_scan_owners(self.workers, self.plan))
            free.return_value = 8192
            self.workers[-1].prepared.pop()
            self.assertFalse(early.retain_scan_owners(self.workers, self.plan))

    def test_preserve_affinity_and_width(self):
        """Two concurrent calls may use three prepared owners, preserving output order."""
        state = dict(taken=False, plan=self.plan, command=["asd"], scene_requested=True,
                     done=Event(), cancel=Event(), workers=self.workers, tasks=[])
        token = early.CURRENT.set(state)
        self.addCleanup(early.CURRENT.reset, token)
        lock, ready = Lock(), Event()
        active = peak = 0

        def measure(window, worker):
            """Synchronize the first pair to exercise the real scoring limit."""
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
                if active == 2:
                    ready.set()
            self.assertTrue(ready.wait(3))
            with lock:
                active -= 1
            return window[0], worker.index

        with upload(), patch.object(memory_budget, "available_mib", return_value=4096), \
                patch.object(pool, "activity_lanes", return_value=2):
            result = list(pool.ordered_windows(self.plan, ["asd"], [], measure))
        self.assertEqual(result, [(i, i % 3) for i in range(7)])
        self.assertEqual(peak, 2)
        for worker in self.workers:
            worker.close_child.assert_called_once()

    def test_screen_lane_is_bounded_to_the_admitted_worker(self):
        """Preserve the serial default, process handoff and a user's explicit opt-out."""
        from voice_studio.vision.scene import streaming, worker_scope

        os.environ.pop("AG_DAG_UI_LANE", None)
        os.environ.pop("VOICE_VIDEO_PARALLEL", None)
        self.assertFalse(streaming.admit_screen_lane())
        with upload(), patch.object(worker_scope, "graphic_preparation_parallel", return_value=True):
            self.assertTrue(streaming.admit_screen_lane())
            with streaming.ui_lane(True) as lane:
                self.assertIsInstance(lane, streaming.ScreenLane)
            with streaming.ui_lane() as lane:
                self.assertIsNone(lane)
            os.environ["AG_DAG_UI_LANE"] = "0"
            self.assertFalse(streaming.admit_screen_lane())
            with streaming.ui_lane(True) as lane:
                self.assertIsNone(lane)

    def test_compact_scoring_keeps_operator_limits(self):
        """Apply CPU ceilings only to child environments and respect allocator overrides."""
        workers = [SimpleNamespace(env={}) for _ in range(3)]
        workers[0].env.update(AG_DAG_SCORE_THREADS="1", MallocLargeCache="1")
        del os.environ["AG_DAG_KEEP_PREPARED"]
        with upload(), patch("sys.platform", "darwin"):
            early.bound_scene_workers(workers, dispatch.MANAGER.plan())
        self.assertEqual(workers[0].env, dict(AG_DAG_SCORE_THREADS="1", MallocLargeCache="1"))
        self.assertEqual(workers[1].env, dict(AG_DAG_SCORE_THREADS="3", MallocLargeCache="0"))
        self.assertEqual(workers[2].env, workers[1].env)
        with upload("local"):
            for worker in workers:
                worker.env.clear()
            early.bound_scene_workers(workers, dispatch.MANAGER.plan())
            self.assertTrue(all(not worker.env for worker in workers))
