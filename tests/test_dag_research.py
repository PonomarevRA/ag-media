"""Check speculative window handoffs, ordered detector queues and shared CPU budgets."""
from concurrent.futures import Future
from contextlib import ExitStack
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from voice_studio import model_manager, overlap_schedule, stream_resources
from voice_studio.core.analysis_cancel import AnalysisCancelled, analysis_cancellation
from voice_studio.vision import early_activity, proxy_ahead
from voice_studio.vision.activity.frames import detection_depth
from voice_studio.vision.video_activity_chunks import activity_windows


class ResearchTests(unittest.TestCase):
    """Use real executors, filesystem ownership checks and a deterministic encoder."""

    def setUp(self):
        """Use isolated media and an admitted three-lane upload."""
        self.root = Path(self.enterContext(TemporaryDirectory()))
        source = self.root / "source.mp4"
        source.write_bytes(b"original")
        self.enterContext(patch("voice_paths.TEMP_DIR", self.root))
        self.enterContext(patch.dict(os.environ, AG_MEDIA_PILOT="1", AG_MEDIA_ASD_PROXY="1",
                                     AG_DAG_RSS_MIB="4608", AG_DAG_PROXY_AHEAD="1", AG_DAG_BALANCE="1",
                                     AG_MEDIA_FLOW_SCHEDULE="1", VOICE_VIDEO_PARALLEL="1", AG_MEDIA_ASR_BUDGET="1"))
        self.rss = self.enterContext(patch.object(stream_resources, "tree_mib", return_value=2000))
        self.budget = SimpleNamespace(threads=14, resident_mib=8192, overlap=True)
        self.enterContext(patch.object(model_manager.MANAGER, "plan", return_value=self.budget))
        self.done = Event()
        self.lanes = [SimpleNamespace() for _ in range(3)]
        self.plan = list(activity_windows(60080))
        self.windows = [(str(source), "mov", start, end, True) for _, _, start, end in self.plan]
        self.calls = []

    def attach(self):
        """Arrange for cleanup after the producer has completely stopped."""
        stack = self.enterContext(ExitStack())
        proxy_ahead.attach(stack, self.lanes, self.plan, self.done)
        return self.lanes[0].proxy_ahead

    def encode(self, command, timeout):
        """Expose the command line and publish a tiny test proxy."""
        self.calls.append((command[:-1], timeout))
        Path(command[-1]).write_bytes(b"encoded")

    def test_exact_lane_and_single_use(self):
        """The first lane advances by three and never lends the same file twice."""
        ahead = self.attach()
        ahead.start(self.encode, self.windows[0])
        ahead.start(self.encode, self.windows[0])
        target = self.root / "moved.mp4"
        self.assertTrue(ahead.take(self.windows[3], target))
        self.assertEqual(b"encoded", target.read_bytes())
        self.assertFalse(ahead.take(self.windows[3], target))
        proxy_ahead.encode(self.encode, self.windows[3], self.root / "direct.mp4")
        self.assertEqual(2, len(self.calls))
        self.assertEqual(self.calls[1], self.calls[0])
        self.assertFalse(self.lanes[1].proxy_ahead.take(self.windows[3], target))

    def test_stale_and_pressure(self):
        """Changed inputs and insufficient or unknown headroom require foreground decoding."""
        ahead = self.attach()
        ahead.start(self.encode, self.windows[0])
        ahead.pending.result()
        Path(self.windows[0][0]).write_bytes(b"changed source")
        self.assertFalse(ahead.take(self.windows[3], self.root / "bad"))
        for memory in (4000, None):
            self.rss.return_value = memory
            ahead.start(self.encode, self.windows[3])
            self.assertFalse(ahead.take(self.windows[6], self.root / "unexpected"))
        self.assertEqual(1, len(self.calls))

    def test_error_and_cancel(self):
        """A speculative miss can retry inline but cancellation must propagate."""
        ahead = self.attach()
        with patch.object(proxy_ahead, "encode", side_effect=ValueError):
            ahead.start(self.encode, self.windows[0])
            self.assertFalse(ahead.take(self.windows[3], self.root / "bad"))
        stop = Event()
        with analysis_cancellation(stop):
            stop.set()
            ahead.start(self.encode, self.windows[0])
            with self.assertRaises(AnalysisCancelled):
                ahead.take(self.windows[3], self.root / "bad")
        self.done.set()
        ahead.start(self.encode, self.windows[0])
        self.assertIsNone(ahead.pending)
        self.assertFalse(self.calls)

    def test_drain(self):
        """Abandoned encodes are cleaned up after pool shutdown."""
        with ExitStack() as stack:
            proxy_ahead.attach(stack, self.lanes, self.plan, self.done)
            ahead = self.lanes[0].proxy_ahead
            ahead.start(self.encode, self.windows[0])
        self.assertFalse(ahead.cache.entries)
        self.assertFalse(list(self.root.rglob("video.mp4")))

    def test_pressure_and_opt_out(self):
        """Skip the entire producer outside pilot limits or for a short plan."""
        with ExitStack() as stack:
            for key, value in (("AG_DAG_RSS_MIB", "3000"), ("AG_MEDIA_PILOT", "0"),
                               ("AG_DAG_PROXY_AHEAD", "0"), ("AG_MEDIA_ASD_PROXY", "0")):
                with patch.dict(os.environ, {key: value}):
                    proxy_ahead.attach(stack, self.lanes, self.plan, self.done)
            proxy_ahead.attach(stack, self.lanes, self.plan[:3], self.done)
        self.assertFalse(any(hasattr(lane, "proxy_ahead") for lane in self.lanes))

    def test_shared_budget(self):
        """Apply a live reservation only for simultaneous diarization, faces and automatic ASR."""
        pending = Future()
        state = dict(tasks=[Future() for _ in self.lanes], speech_width=2, scene_requested=True)
        token = early_activity.CURRENT.set(state)
        self.addCleanup(early_activity.CURRENT.reset, token)
        with patch.dict(os.environ, AG_DAG_AUDIO_RESERVE="1"):
            self.assertEqual(6, overlap_schedule.speech_threads(8))
            self.assertEqual(4, overlap_schedule.speech_threads(8, diarization=pending))
            self.assertEqual(2, overlap_schedule.speech_threads(2, diarization=pending))
            pending.set_result(None)
            self.assertEqual(6, overlap_schedule.speech_threads(8, diarization=pending))

    def test_detector_fifo(self):
        """Bound pending frames even when an identical neighbor shares a detector result."""
        import numpy as np
        from voice_studio.workers.light_asd_worker import parallel_detections

        consumed = []
        started = []
        depth = 12

        def source():
            """Refuse unbounded prefetch and include a cut inside a repeated pair."""
            for index in range(39):
                self.assertLess(index - len(consumed), depth)
                yield SimpleNamespace(number=index, cut=index == 5, color=np.full((2, 2), index // 2, np.uint8))

        def detect(frame):
            """Return mutable output to detect aliasing across repeated frames."""
            started.append(1)
            return None, frame.copy()

        result = parallel_detections(source(), lambda: SimpleNamespace(detect=detect), workers=2,
                                     reuse_identical=True, depth=depth)
        for sample, pixels, measured in result:
            self.assertEqual(sample.number, len(consumed))
            self.assertTrue(measured)
            self.assertEqual(int(pixels[0, 0]), sample.number // 2)
            pixels.fill(255)
            consumed.append(sample.number)
        self.assertEqual(39, len(consumed))
        self.assertEqual(21, len(started))

    def test_lossless_pipe(self):
        """Change only temporary native PNG compression. Preserve seek and thumbnail settings."""
        from voice_studio.speech.speaker_photos import frame_at

        with patch("subprocess.check_output", return_value=b"") as run:
            with patch.dict(os.environ, AG_DAG_PNG_PIPE="1"):
                frame_at("movie", "mov", 1599, native=True)
                tuned = run.call_args.args[0]
                frame_at("movie", "mov", 1599)
                self.assertNotIn("-compression_level", run.call_args.args[0])
                with patch.dict(os.environ, AG_MEDIA_PILOT="0"):
                    frame_at("movie", "mov", 1599, native=True)
                    normal = run.call_args.args[0]
        pos = tuned.index("-compression_level")
        self.assertEqual("0", tuned[pos + 1])
        self.assertEqual(normal, tuned[:pos] + tuned[pos+2:])

    def test_queue_budget(self):
        """Bound new full-resolution gray and color pixels by bytes and count."""
        for size in ((360, 640), (640, 640), (1920, 1080), (4096, 4096)):
            extra = detection_depth(2, size, self.budget, 4608) - 4
            self.assertTrue(0 <= extra <= 24)
            self.assertLessEqual(extra * size[0] * size[1] * 4, 32 * 1024**2)
        self.assertEqual(4, detection_depth(2, (640, 640), self.budget, 3000))
        self.budget.overlap = False
        self.assertEqual(4, detection_depth(2, (640, 640), self.budget, 4608))
