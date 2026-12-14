"""Cross-model sharing must preserve the frame source, order, ceilings and cancellation."""
from concurrent.futures import Future
from contextlib import ExitStack
from dataclasses import replace
import os
from threading import Event
import unittest
from unittest.mock import patch

from voice_studio import flow_schedule as scheduler
from voice_studio.core.analysis_cancel import AnalysisCancelled
from voice_studio.model_manager import ModelManager, Plan
from voice_studio.vision import early_activity, video_revolver
from voice_studio.vision.activity_window_pool import make_workers


class ScheduleTests(unittest.TestCase):
    """Use bounded synthetic windows to isolate scheduler contracts from inference noise."""

    def setUp(self):
        """Start with an eligible device and completed request-private decoder."""
        self.enterContext(patch.dict(os.environ, {"AG_MEDIA_PILOT": "1"}, clear=True))
        self.plan = Plan(14, 49152, 9000, 4, True, True)
        self.source = Future()
        self.source.set_result("shared-frames.mkv")
        self.windows = [(0, 10, 0, 11), (30, 40, 29, 41)]

    def test_rebudget_at_window(self):
        """Respect a changing CPU cap, memory-induced batch size and the caller's own ceiling."""
        manager = ModelManager()
        os.environ["AG_MEDIA_FLOW_FACE_LANES"] = "3"
        plans = [self.plan, self.plan, replace(self.plan, threads=6), replace(self.plan, vision_batch=1), self.plan]
        with patch.object(manager, "plan", side_effect=plans), patch.object(scheduler.policy, "event") as events:
            self.assertEqual(manager.face_workers(3, preparing=True), 2)
            self.assertEqual(manager.face_workers(3), 3)
            self.assertEqual(manager.face_workers(3), 1)
            self.assertEqual(manager.face_workers(3), 1)
            self.assertEqual(manager.face_workers(1), 1)
            self.assertEqual(events.call_count, 5)

    def test_opt_out_and_budget(self):
        """Do not speculate on low-memory or low-CPU hosts, or with a manual opt-out."""
        self.assertTrue(scheduler.can_prepare(self.plan))
        self.assertFalse(scheduler.can_prepare(replace(self.plan, resident_mib=512)))
        self.assertFalse(scheduler.can_prepare(replace(self.plan, threads=4)))
        self.assertFalse(scheduler.can_prepare(replace(self.plan, overlap=False)))
        for flag, value in (("AG_MEDIA_PRELOAD_FACES", "0"), ("VOICE_YUNET_SAMPLING", "adaptive"),
                            ("AG_MEDIA_PILOT", "0"), ("AG_MEDIA_FLOW_SCHEDULE", "0")):
            with patch.dict(os.environ, {flag: value}):
                self.assertFalse(scheduler.can_prepare(self.plan))
        with patch.dict(os.environ, AG_MEDIA_FLOW_SCHEDULE="0"):
            self.assertEqual(ModelManager().face_workers(4, preparing=True), 4)

    def test_shared_preparation(self):
        """The prepared window uses the completed decoder output and no speech-dependent data."""
        with patch.object(early_activity.MANAGER, "plan", return_value=self.plan), \
                patch.object(video_revolver, "raw_activity_window") as scan:
            worker = object()
            early_activity.prepare(worker, self.windows, "original", "fmt", 3, Event(), Event(), None, self.source)
            scan.assert_called_once_with("shared-frames.mkv", None, 0, "fmt", 0, 11, [], None, worker,
                                         people_count=3, prepare=True)

    def test_raced_and_cancelled(self):
        """Skip work when ASR is already done and never resurrect cancelled scans."""
        done, cancel = Event(), Event()
        with patch.object(early_activity.MANAGER, "plan", return_value=replace(self.plan, resident_mib=10)), \
                patch.object(video_revolver, "raw_activity_window") as scan:
            args = (object(), self.windows, "original", "fmt", 3, done, cancel, None, self.source)
            early_activity.prepare(*args)
            done.set()
            early_activity.prepare(*args)
            cancel.set()
            with self.assertRaises(AnalysisCancelled):
                early_activity.prepare(*args)
            scan.assert_not_called()

    def test_private_lane_environment(self):
        """Worker lane hints must never leak to unrelated uploads or change model signatures."""
        with ExitStack() as stack:
            sessions = make_workers(stack, ["unused"], [], 3)
            self.assertEqual([s.env["AG_MEDIA_FLOW_FACE_LANES"] for s in sessions], ["3"] * 3)
            self.assertNotIn("AG_MEDIA_FLOW_FACE_LANES", os.environ)
            self.assertTrue(all("VOICE_CPU_BUDGET" not in s.env for s in sessions))


    def test_native_detector_contract(self):
        """Install the optional YuNet adapter on private detector creation, retaining an import fallback."""
        import sys
        from types import SimpleNamespace
        from unittest.mock import Mock
        from voice_studio.core.optional_runtime import runtime_path
        self.enterContext(patch.object(sys, "path", [str(runtime_path("vision")), *sys.path]))
        try:
            from voice_studio.workers import light_asd_worker as worker
        except ImportError as exc:
            self.skipTest(f"Requires Studio vision dependencies: {exc}")
        video, detector, wrapped = Mock(), object(), object()
        video.get.side_effect = lambda prop: {worker.cv2.CAP_PROP_FPS: 25,
                                              worker.cv2.CAP_PROP_FRAME_WIDTH: 320,
                                              worker.cv2.CAP_PROP_FRAME_HEIGHT: 240}[prop]
        wrapper = Mock(return_value=wrapped)
        self.enterContext(patch.object(worker.cv2, "VideoCapture", return_value=video))
        self.enterContext(patch.object(worker.cv2, "FaceDetectorYN", SimpleNamespace(create=Mock(return_value=detector))))
        self.enterContext(patch.object(worker, "model_resource", return_value="resolved-path"))

        def detect(source, create_detector, sampling, **kwargs):
            """Expose the actual detector supplied to the per-thread initializer."""
            yield create_detector()

        self.enterContext(patch.object(worker, "detect_source_frames", detect))
        self.enterContext(patch.object(worker, "scan_tracks", lambda stream, *args: next(stream)))
        for module, expected in ((None, detector), (SimpleNamespace(wrap_yunet=wrapper), wrapped)):
            with patch.dict(sys.modules, {"voice_studio.flow_native": module}):
                self.assertIs(worker.load_frames("unused", "model", None, None), expected)
        wrapper.assert_called_once_with(detector, "resolved-path")

    def test_committed_workers_preserve_lane_order(self):
        """Consume exactly one decoded window per lane, leaving subsequent windows for scoring."""
        self.enterContext(patch.object(early_activity.MANAGER, "plan", return_value=self.plan))
        self.enterContext(patch.object(early_activity, "activity_lanes", return_value=3))
        self.enterContext(patch.object(early_activity, "is_replacement", return_value=False))
        self.enterContext(patch.object(video_revolver, "probe_video", return_value=(True, 53000)))
        self.enterContext(patch.object(early_activity, "worker_command", return_value=["asd"]))

        def record(source, wav, start_ms, fmt, start, end, spans, photos, worker, **options):
            """Mark the same immutable preparation key as the native window protocol."""
            worker.prepared.add((str(source), fmt, start, end, options["people_count"]))

        self.enterContext(patch.object(video_revolver, "raw_activity_window", record))
        plan = list(early_activity.activity_windows(53000))
        with early_activity.preload("original", "fmt", 3, decoded=self.source):
            state = early_activity.CURRENT.get()
            for future in state["tasks"]:
                future.result(timeout=3)
            workers = early_activity.take_workers(plan, ["asd"], 3)
            self.assertEqual(len(workers), 3)
            for i, worker in enumerate(workers):
                _, _, start, end = plan[i]
                self.assertEqual(worker.prepared, {("shared-frames.mkv", "fmt", start, end, 3)})
        self.assertIsNone(early_activity.CURRENT.get())
        with patch.dict(os.environ, AG_MEDIA_FLOW_SCHEDULE="0"):
            with early_activity.preload("original", "fmt", 3, decoded=self.source):
                self.assertIsNone(early_activity.CURRENT.get())
