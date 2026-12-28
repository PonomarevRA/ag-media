"""Check that speculative UI leaves timelines and the OCR repair policy intact."""

from concurrent.futures import Future, ThreadPoolExecutor
import json
import os
from pathlib import Path
import tempfile
from threading import Event
import unittest
from unittest.mock import Mock, patch

try:
    import cv2
    import numpy as np
except ModuleNotFoundError:
    cv2 = None
else:
    from voice_studio import inference_pilot
    from voice_studio.core.analysis_cancel import AnalysisCancelled, analysis_cancellation
    from voice_studio.vision import ocr_session, scene_ocr, scene_prefetch
    from voice_studio.vision.scene import early_ui
    from voice_studio.vision.ui_activity import UIActivity


@unittest.skipIf(cv2 is None, "requires vision runtime")
@patch.dict(os.environ, AG_DAG_UI="1")
class EarlyUITests(unittest.TestCase):
    def test_reordered_pixels_replay_final_shots_without_contour_or_tile_work(self):
        """Replay proposals only for matching pixels and recompute temporal facts."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "0000.jpg"
            image = np.zeros((480, 540, 3), np.uint8)
            cv2.rectangle(image, (60, 140), (400, 360), (0, 255, 0), 3)
            cv2.imwrite(str(path), image)
            data = json.loads(json.dumps(early_ui.measure(Path(folder), [3])))
            image = cv2.imread(str(path))
        expected, actual = UIActivity(), UIActivity(early=data)
        samples = [dict(timeMs=stamp, shot=shot) for stamp, shot in [(50, 0), (80, 0), (140, 1)]]
        for row in samples:
            expected.add(image, row)
        with patch("voice_studio.vision.ui_activity.outline_candidates", side_effect=AssertionError):
            for row in samples:
                actual.add(image, row)
        self.assertTrue(expected.panels)
        self.assertEqual(actual.summary(), expected.summary())
        self.assertEqual(actual.reused, 2)
        tiles = scene_prefetch.TileCounts(Mock(), data)
        tiles.submit("0012.jpg", image)
        self.assertEqual(tiles.finish(), {"0012.jpg": 0})
        tiles.pool.submit.assert_not_called()
        self.assertIsNone(early_ui.lookup(data, image.reshape((540, 480, 3))))
        with patch.dict(os.environ, AG_DAG_UI="0"):
            self.assertIsNone(early_ui.lookup(data, image))
        image[0, 0, 0] ^= 1
        self.assertIsNone(early_ui.lookup(data, image))
        with ThreadPoolExecutor(max_workers=1) as pool:
            tiles = scene_prefetch.TileCounts(pool, data)
            tiles.submit("0000.jpg", image)
            self.assertEqual(tiles.finish(), {"0000.jpg": 0})
            self.assertEqual(tiles.reused, 0)

    def test_missing_frame_and_stale_runtime_are_misses(self):
        """An unavailable JPEG or a different runtime cannot produce a hit."""
        with tempfile.TemporaryDirectory() as folder, patch.object(cv2, "imread", return_value=None):
            self.assertEqual(early_ui.measure(Path(folder), [3])["frames"], {})
        image = np.zeros((100, 100, 3), np.uint8)
        data = dict(revision="unknown", frames={early_ui.pixel_key(image): {"tiles": 4}})
        self.assertIsNone(early_ui.lookup(data, image))


@unittest.skipIf(cv2 is None, "requires vision runtime")
@patch.dict(os.environ, AG_DAG_VISION="1", AG_MEDIA_OCR_BATCH="0")
class VisionRecoveryTests(unittest.TestCase):
    def setUp(self):
        """Use the actual session and lane lifecycle with isolated native I/O."""
        self.pool = Mock()
        with patch.dict(os.environ, AG_MEDIA_OCR_BATCH="0"):
            self.sessions = ocr_session.Sessions(self.pool)
        self.sessions.schedule = None
        token = ocr_session.ACTIVE.set(self.sessions)
        self.addCleanup(ocr_session.ACTIVE.reset, token)
        self.binary = inference_pilot.ROOT / "bin/scene-ocr"
        self.jobs = [(index, str(index)) for index in range(49)]
        self.launch = self.enterContext(patch.object(ocr_session.subprocess, "Popen"))
        self.launch.return_value.poll.return_value = None
        self.enterContext(patch.object(scene_ocr.subprocess, "check_output", side_effect=AssertionError))

    def test_studio_defaults_to_one_recovery_in_both_modes(self):
        """Keep the same deadline and fallback policy when toggling the graph backend."""
        with patch.dict(os.environ, AG_MEDIA_PILOT="1"):
            del os.environ["AG_DAG_VISION"]
            for toggle in ("0", "1"):
                os.environ["AG_MEDIA_USE_CONTAINER"] = toggle
                self.assertTrue(ocr_session.recover_vision_start())
            os.environ["AG_DAG_VISION"] = "0"
            self.assertFalse(ocr_session.recover_vision_start())

    def test_slow_compilation_keeps_first_helper_and_the_original_deadline(self):
        """A 29 s cold start fits the existing budget with eight seconds left for further crops."""
        rows = [[index] for index in range(49)]
        chunks = [rows[start:start+12] for start in range(1, 49, 12)]
        clock = [0.]

        def compile_and_read(timeout):
            """Advance the simulated clock only for the initial native compilation."""
            self.assertEqual(timeout, 32)
            clock[0] = 29.
            return rows[:1]

        reply = self.pool.submit.return_value.result
        reply.side_effect = [*chunks]
        first = Mock()
        first.result.side_effect = compile_and_read
        self.pool.submit.side_effect = [first, *([self.pool.submit.return_value] * len(chunks))]
        with patch.object(ocr_session, "monotonic", side_effect=lambda: clock[0]), \
             patch.object(scene_ocr, "monotonic", side_effect=lambda: clock[0]):
            actual = scene_ocr.vision_batches(self.binary, self.jobs, 2, allow_fallback=True)
        self.assertEqual(actual, rows)
        self.assertEqual(self.launch.call_count, 1)
        self.assertTrue(all(call.kwargs["timeout"] <= 8 for call in reply.call_args_list))

    def test_cold_stall_recovers_and_preserves_alignment(self):
        """Retry only the failed slot, retain exactly one warm lane and keep the deadline."""
        rows = [[index] for index in range(49)]
        chunks = [rows[start:start+12] for start in range(1, 49, 12)]
        self.pool.submit.return_value.result.side_effect = [TimeoutError(), rows[:1], *chunks]
        with patch.object(self.sessions, "read", wraps=self.sessions.read) as read:
            result = scene_ocr.vision_batches(self.binary, self.jobs, 2, allow_fallback=True)
        self.assertEqual(result, rows)
        self.assertEqual(self.launch.call_count, 2)
        self.launch.return_value.kill.assert_called_once()
        self.launch.return_value.wait.assert_called_once()
        self.assertEqual([call.args[1] for call in read.call_args_list[:2]], [["0"], ["0"]])
        deadline = read.call_args_list[0].args[-1]
        self.assertTrue(all(call.args[-1] <= deadline for call in read.call_args_list))
        self.assertFalse(self.sessions.startup_stalled())
        self.assertEqual(sum(bool(lane.starts) for lane in self.sessions.lanes), 1)

    def test_repeated_timeout_leaves_fallback_and_no_children(self):
        """Two stalls preserve every missing slot and suppress later automatic retries."""
        self.pool.submit.return_value.result.side_effect = TimeoutError()
        self.assertEqual(scene_ocr.vision_batches(self.binary, self.jobs, 2, allow_fallback=True), [None]*49)
        self.assertEqual(scene_ocr.native_readings(self.jobs, 2, False, False, allow_fallback=True), [None]*49)
        self.assertEqual(self.launch.call_count, 2)
        self.assertEqual(self.launch.return_value.wait.call_count, 2)
        self.assertTrue(all(lane.process is None for lane in self.sessions.lanes))

    def test_cancel_during_native_wait_reaps_without_retry(self):
        """Propagate user cancellation before repair can launch another child."""
        stop = Event()
        self.pool.submit.return_value.done.return_value = False
        self.pool.submit.side_effect = lambda *args: stop.set() or self.pool.submit.return_value
        with analysis_cancellation(stop), self.assertRaises(AnalysisCancelled):
            scene_ocr.vision_batches(self.binary, self.jobs, 2, allow_fallback=True)
        self.launch.assert_called_once()
        self.launch.return_value.wait.assert_called_once()

    def test_cancel_at_ready_reply_stops_before_split_or_retry(self):
        """A ready Future must not bypass cancellation or start four more chunks."""
        self.assert_cancelled_on_first_reply()

    def assert_cancelled_on_first_reply(self):
        """Stop the upload at the first completed crop and require immediate cleanup."""
        stop = Event()

        def completed(exchange, child, paths):
            """Set the stop flag before the caller observes the completed exchange."""
            reply = Future()
            reply.set_result([[] for _ in paths])
            stop.set()
            return reply

        self.pool.submit.side_effect = completed
        with analysis_cancellation(stop), self.assertRaises(AnalysisCancelled):
            scene_ocr.vision_batches(self.binary, self.jobs, 2, allow_fallback=True)
        self.pool.submit.assert_called_once()
        self.launch.return_value.wait.assert_called_once()

    def test_cancel_at_ready_reply_in_default_studio_modes(self):
        """Test each public switch value without relying on a developer override."""
        with patch.dict(os.environ, AG_MEDIA_PILOT="1"):
            del os.environ["AG_DAG_VISION"]
            for toggle in ("0", "1"):
                with self.subTest(toggle=toggle):
                    os.environ["AG_MEDIA_USE_CONTAINER"] = toggle
                    self.launch.reset_mock()
                    self.pool.reset_mock()
                    self.assert_cancelled_on_first_reply()
                    stop = Event()
                    pending = Mock()
                    pending.done.return_value = False
                    with analysis_cancellation(stop), self.assertRaises(AnalysisCancelled):
                        stop.set()
                        ocr_session.Lane()._reply(pending, 0)
                    pending.result.assert_not_called()

    def test_cancel_at_failed_reply_blocks_one_shot_fallback(self):
        """An I/O failure concurrent with cancellation cannot start a new process."""
        stop = Event()
        reply = Future()
        reply.set_exception(OSError("stream closed"))
        self.pool.submit.side_effect = lambda *args: stop.set() or reply
        with analysis_cancellation(stop), self.assertRaises(AnalysisCancelled):
            scene_ocr.vision_batches(self.binary, self.jobs, 2, allow_fallback=True)
        self.pool.submit.assert_called_once()
        self.launch.return_value.wait.assert_called_once()

    def test_cancel_during_startup_blocks_first_upload(self):
        """Kill a child created during cancellation before submitting any paths."""
        stop = Event()
        self.launch.side_effect = lambda *args, **kwargs: stop.set() or self.launch.return_value
        with analysis_cancellation(stop), self.assertRaises(AnalysisCancelled):
            scene_ocr.vision_batches(self.binary, self.jobs, 2, allow_fallback=True)
        self.pool.submit.assert_not_called()
        self.launch.return_value.wait.assert_called_once()
