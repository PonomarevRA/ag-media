"""Exercise admission, speculative validation, cleanup and cancellation without model files."""
import os
from pathlib import Path
from threading import Event
import unittest
from unittest.mock import patch

from voice_studio import compute_schedule as scheduler
from voice_studio.core.analysis_cancel import AnalysisCancelled
from voice_studio.model_manager import Plan
from voice_studio.vision import geometry_track

HOST = Plan(14, 16384, 8192, 4, True, True)
SOURCE = Path("/source.mp4")
META = {"durationMs": 2000, "streams": [{"kind": "video", "width": 80, "height": 50}]}
CLOCK = (tuple((i, i * 100) for i in range(20)), ())


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        """Substitute only the shared store and native measurement boundary."""
        self.enterContext(patch.dict(os.environ, AG_MEDIA_PILOT="1", AG_MEDIA_FLOW_SCHEDULE="1",
                                     AG_MEDIA_GEOMETRY_OVERLAP="1"))
        self.plan = self.enterContext(patch.object(scheduler.MANAGER, "plan", return_value=HOST))
        self.store = self.enterContext(patch.object(scheduler, "geometry_input",
                                                    return_value=(Path("/shared"), CLOCK)))
        self.identity = self.enterContext(patch.object(scheduler, "identity", return_value=(1,)))
        self.measure = self.enterContext(patch.object(geometry_track, "measure_window_frames",
                                                      side_effect=lambda a, b, samples, req: list(samples)))

    def scope(self):
        """Create an isolated upload job and restore the caller on exit."""
        return scheduler.schedule_upload(SOURCE, META, True, True, True)

    def finish(self, cuts=()):
        """Ask for the final geometry using the normal scene clock and dimensions."""
        return scheduler.completed_geometry(SOURCE, "mp4", cuts, {}, 72, True, True, (80, 50))

    def test_parallel_and_busy(self):
        """The scene may progress while measurement is blocked. Nested requests cannot steal it."""
        started, release = Event(), Event()

        def wait_for_scene(inputs, folder, rows, request):
            """Expose the moment the simulated worker starts."""
            started.set()
            if not release.wait(5):
                raise TimeoutError
            return list(rows)

        self.measure.side_effect = wait_for_scene
        with self.scope():
            scheduler.scene_ready("mp4", [], {})
            try:
                self.assertTrue(started.wait(2))
                with self.scope():
                    scheduler.scene_ready("mp4", [], {})
                    self.assertIsNone(self.finish())
            finally:
                release.set()
            self.assertTrue(self.finish()[0])
        self.assertEqual(self.measure.call_count, 1)
        self.assertEqual(self.measure.call_args.args[3]["workerLimit"], 2)

    def test_original_requires_verified_clock_and_stable_path(self):
        """Schedule a verified original and reject a changed path or missing clock."""
        self.store.return_value = SOURCE.resolve(), None
        with self.scope():
            scheduler.scene_ready("mp4", [], {})
            self.assertIsNone(self.finish())
        self.measure.assert_not_called()
        self.store.return_value = SOURCE.resolve(), CLOCK
        with self.scope():
            scheduler.scene_ready("mp4", [], {})
            self.assertTrue(self.finish()[0])
        with self.scope():
            scheduler.scene_ready("mp4", [], {})
            self.store.return_value = Path("/other"), CLOCK
            self.assertIsNone(self.finish())
        self.assertEqual(self.measure.call_count, 2)

    def test_budget(self):
        """Honor resource pressure at upload and again when scene work starts."""
        self.assertEqual(scheduler.geometry_width(HOST, 10), 2)
        self.assertEqual(scheduler.geometry_width(Plan(32, 32768, 12288, 4, True, False), 10), 3)
        for plan in (Plan(6, 8192, 2048, 2, True, False), Plan(16, 8192, 1024, 4, True, True),
                     Plan(16, 8192, 2048, 2, False, True)):
            self.plan.side_effect = [HOST, plan]
            with self.scope():
                scheduler.scene_ready("mp4", [], {})
                self.assertIsNone(self.finish())
        self.measure.assert_not_called()

    def test_changed_plan(self):
        """A final shot boundary or a replaced file invalidates the earlier observation."""
        with self.scope():
            scheduler.scene_ready("mp4", [], {})
            self.assertIsNone(self.finish({800}))
        with self.scope():
            scheduler.scene_ready("mp4", [], {})
            self.identity.return_value = (2,)
            self.assertIsNone(self.finish())

    def test_incomplete(self):
        """Never accept missing, duplicated or out-of-order measurements."""
        for alter in (lambda rows: rows[:1], lambda rows: [rows[0]] * len(rows), lambda rows: rows[::-1]):
            self.measure.side_effect = lambda a, b, rows, req: alter(rows)
            with self.scope():
                scheduler.scene_ready("mp4", [], {})
                self.assertIsNone(self.finish())
        self.assertEqual(self.measure.call_count, 3)

    def test_failure_releases_capacity(self):
        """Both pool initialization failure and a failed worker allow subsequent work."""
        with patch.object(scheduler, "ThreadPoolExecutor", side_effect=RuntimeError):
            with self.scope():
                scheduler.scene_ready("mp4", [], {})
                self.assertIsNone(self.finish())
        self.measure.side_effect = OSError
        with self.scope():
            scheduler.scene_ready("mp4", [], {})
            self.assertIsNone(self.finish())
        self.measure.side_effect = AnalysisCancelled
        with self.scope():
            scheduler.scene_ready("mp4", [], {})
            with self.assertRaises(AnalysisCancelled):
                self.finish()
        self.assertEqual(self.measure.call_count, 2)

    def test_disabled_or_long(self):
        """Keep the sequential path available for long videos and operator opt-out."""
        with patch.dict(os.environ, AG_MEDIA_GEOMETRY_OVERLAP="0"), self.scope():
            scheduler.scene_ready("mp4", [], {})
        with patch.dict(META, durationMs=121000), self.scope():
            scheduler.scene_ready("mp4", [], {})
        self.store.assert_not_called()
