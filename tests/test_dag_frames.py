"""Verify bounded CPU, RGB, panel overlap and frame queue experiments."""
from concurrent.futures import Future, ThreadPoolExecutor
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from voice_studio.vision.scene.concurrent_passes import start_dense


class FramesTests(unittest.TestCase):
    """Separate the optional scheduling policy from native inference and external models."""

    def setUp(self):
        """Keep experiments local to each test and suppress pilot logging."""
        self.enterContext(patch.dict(os.environ, AG_MEDIA_PILOT="1", AG_DAG_PROFILE="0",
                                     AG_DAG_DENSE_AHEAD="1", AG_DAG_SMOOTH_LEAD="1", AG_DAG_RGB_PIPE="1",
                                     AG_DAG_PNG_PIPE="1", AG_DAG_FRAME_THREADS="1", AG_MEDIA_PILOT_EVENTS=""))

    def test_rgb_values_and_bounds(self):
        """RGB bytes may start with whitespace or a comment character. Reject all other shapes."""
        from voice_studio.speech.speaker_photos import _ppm_bgr
        payload = bytes([10, 35, 0, 1, 3, 254])
        header = b"P6\n2 1\n255\n"
        image = _ppm_bgr(header + payload)
        self.assertEqual(image.tolist(), [[[0, 35, 10], [254, 3, 1]]])
        for data in (header + payload[:-1], header + payload + b"x", b"P6\n1 1\n65535\n" + payload,
                     b"P3\n1 1\n255\n123", b"", b"P6\n0 0\n255\n"):
            self.assertIsNone(_ppm_bgr(data))

    def test_fallback_and_stream_options(self):
        """An unsupported PPM gets one PNG read at the original seek and protocol restrictions."""
        from voice_studio.speech.speaker_photos import frame_at
        with patch("subprocess.check_output", side_effect=[b"bad", b"", b""]) as read:
            frame_at("source", "mov", 1250, native=True)
            frame_at("source", "mov", 1250)
        rgb, png, thumb = [call.args[0] for call in read.call_args_list]
        self.assertIn("ppm", rgb)
        self.assertNotIn("-compression_level", rgb)
        self.assertIn("png", png)
        self.assertIn("mjpeg", thumb)
        self.assertNotIn("-threads:v", thumb)
        for cmd in (rgb, png):
            self.assertEqual(cmd[cmd.index("-ss")+1], "1.250")
            self.assertIn("file,pipe", cmd)
            self.assertIn("-threads:v", cmd[:cmd.index("-i")])
            self.assertIn("-threads:v", cmd[cmd.index("-i"):])

    def test_timeout_is_not_retried(self):
        """Do not give a hanging source another four seconds."""
        from subprocess import TimeoutExpired
        from voice_studio.speech.speaker_photos import frame_at
        with patch("subprocess.check_output", side_effect=TimeoutExpired("ffmpeg", 4)) as read:
            with self.assertRaises(TimeoutExpired):
                frame_at("source", "mov", 0, native=True)
        self.assertEqual(read.call_count, 1)

    def test_smooth_limits(self):
        """Extra pixels rise monotonically without increasing the high-memory limit."""
        from voice_studio.vision.activity.frames import detection_depth
        budget = SimpleNamespace(threads=14, overlap=True, resident_mib=0)
        previous = 4
        for available in range(5800, 8650, 11):
            budget.resident_mib = available
            size = detection_depth(2, (640, 360), budget, 4608)
            self.assertTrue(previous <= size <= 28)
            if available < 6144:
                self.assertEqual(size, 4)
            previous = size
        self.assertEqual(previous, 28)
        budget.resident_mib = 7168
        self.assertEqual(detection_depth(2, (640, 360), budget, 4608), 22)
        with patch.dict(os.environ, AG_DAG_SMOOTH_LEAD="0"):
            self.assertEqual(detection_depth(2, (640, 360), budget, 4608), 4)
        self.assertEqual(detection_depth(2, (640, 360), budget, 3500), 4)
        budget.overlap = False
        self.assertEqual(detection_depth(2, (640, 360), budget, 4608), 4)

    def test_defer_until_stable(self):
        """Never plan from unfinished OCR or from readings that can still change."""
        primary = Future()
        screen = SimpleNamespace(request={"scrollClock": [1]}, screens=Mock(), pending_dense=None)
        objects = SimpleNamespace(display_candidates=[])
        worker = Mock()
        start_dense(worker, Mock(), primary, screen, objects, Mock())
        primary.set_result(({}, {}, 0, 0))
        objects.display_candidates.append("retry")
        start_dense(worker, Mock(), primary, screen, objects, Mock())
        screen.screens.retain_recognized_screens.assert_not_called()
        worker.submit.assert_not_called()

    def test_private_dense_snapshot(self):
        """The supplemental pass gets a private plan after OCR, with ordered output."""
        primary = Future()
        primary.set_result(({10: []}, {}, 0, 0))
        candidates = [(1, 10, "frame", {"box": [1, 2, 3, 4]})]
        index = SimpleNamespace(scroll_candidates=candidates, retain_recognized_screens=Mock())
        screen = SimpleNamespace(folder="work", request={"scrollClock": [1]}, screens=index)
        with ThreadPoolExecutor(1) as worker, ThreadPoolExecutor(2) as edges:
            start_dense(worker, edges, primary, screen, SimpleNamespace(display_candidates=[]),
                        lambda folder, request, rows: rows)
            candidates[0][3]["box"][1] = 5
            self.assertEqual(screen.pending_dense.result()[0][3]["box"], [1, 2, 3, 4])
            index.retain_recognized_screens.assert_called_once_with({10: []})
