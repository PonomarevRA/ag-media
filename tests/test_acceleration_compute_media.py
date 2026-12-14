"""Verify frame-store integrity, original timing, OCR ordering and cancellation."""
import os
from pathlib import Path
import sys
import tempfile
from time import monotonic
import unittest
from unittest.mock import patch

from voice_studio.core.analysis_cancel import AnalysisCancelled
from voice_studio.vision import shared_frames as store
from voice_studio.vision import ocr_session as ocr
from voice_studio.vision.video_revolver import probe_video


class DecodeTests(unittest.TestCase):
    """Cover both normal eligibility and safe rejection of changed video inputs."""

    def setUp(self):
        """Use a 30 fps stream with an endpoint between two whole milliseconds."""
        self.meta = dict(width=720, height=1280, nb_frames="1580", duration="52.666667",
                         avg_frame_rate="30/1", r_frame_rate="30/1", pix_fmt="yuv420p",
                         codec_name="hevc", sample_aspect_ratio="1:1", color_space="bt709")
        self.enterContext(patch.dict(os.environ, AG_MEDIA_PILOT="1", AG_MEDIA_SHARED_DECODE="1"))
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_require_even_cfr_and_disk(self):
        """Reject rotation, unexpected format, variable rate, missing space and oversize inputs."""
        frames, rate, size = store.plan(self.meta, 12 * store.GIB)
        self.assertEqual((frames, rate), (1580, 30))
        self.assertLess(size, store.CAP)
        with self.assertRaises(ValueError):
            store.plan(self.meta, size)
        for override in (dict(width=721), dict(pix_fmt="yuv444p"), dict(avg_frame_rate="24/1"),
                         dict(side_data_list=[{}]), dict(width=3840, height=2160)):
            with self.subTest(override=override), self.assertRaises(ValueError):
                store.plan(self.meta | override, 20 * store.GIB)

    def test_clock_and_duration(self):
        """Permit container quantization but preserve the exact source duration."""
        store.verify_clock([0, .033, .067], 3, 30, .000501)
        for points in ([0, .033], [0, .033, .033], [0, .033, .069]):
            with self.assertRaises(ValueError):
                store.verify_clock(points, 3, 30, .000501)
        response = b'{"streams":[{}],"format":{"duration":"52.666","tags":{"AG_SOURCE_DURATION":"52.666667"}}}'
        with patch("voice_studio.vision.video_revolver.analysis_check_output", return_value=response):
            self.assertEqual(probe_video(self.work/"shared-frames.mkv", "matroska", timing=True), (True, 52667))
            self.assertEqual(probe_video(self.work/"other.mkv", "matroska", timing=True), (True, None))

    def test_incomplete_video_reverts_and_cancellation_propagates(self):
        """A missing packet must never silently shorten a timeline."""
        source = self.work / "source.mp4"
        pts = [i/30 for i in range(1580)]
        result = self.meta | dict(source_duration=self.meta["duration"])
        (self.work/"shared-frames.mkv").touch()
        with patch.object(store, "probe", side_effect=[self.meta, pts, result, pts[:-1]]), \
                patch.object(store, "ffmpeg") as decode, patch.object(store.shutil, "disk_usage") as disk:
            disk.return_value.free = 20 * store.GIB
            self.assertEqual(store.shared_frames(source, self.work, "mov"), source)
            decode.assert_called_once()
        with patch.object(store, "probe", side_effect=AnalysisCancelled):
            with self.assertRaises(AnalysisCancelled):
                store.shared_frames(source, self.work, "mov")


class SessionTests(unittest.TestCase):
    """Use a real isolated child process without invoking the platform OCR backend."""

    def setUp(self):
        """Create a minimal stand-in for the JSON-lines native protocol."""
        self.enterContext(patch.dict(os.environ, AG_MEDIA_PILOT="1", AG_MEDIA_OCR_STREAM="1"))
        # A newly written executable can take seconds to start on its first macOS launch.
        # Keep a real subprocess and the original deadlines, using the existing interpreter.
        self.helper = "echo"
        scripts = {
            "echo": "import sys\nfor line in sys.stdin.buffer: sys.stdout.buffer.write(line)",
            "stall": "import time; time.sleep(5)",
            "malformed": "print('[]')",
        }
        popen = ocr.subprocess.Popen

        def start_helper(command, **kwargs):
            """Substitute only the fixture binary. Preserve actual pipes and process lifetime."""
            name, mode = command
            self.assertEqual(mode, "--stream")
            return popen([sys.executable, "-I", "-S", "-u", "-c", scripts[name], mode], **kwargs)

        self.enterContext(patch.object(ocr.subprocess, "Popen", start_helper))

    def test_reuse_and_disposal(self):
        """Reuse only inside a single scene, preserving Unicode and order."""
        with ocr.scene_sessions():
            scope = ocr.ACTIVE.get()
            for paths in (["тест", "b"], ["second\nline"]):
                self.assertEqual(scope.read(self.helper, paths, monotonic()+2), paths)
            self.assertEqual(sum(lane.starts for lane in scope.lanes), 1)
        self.assertIsNone(ocr.ACTIVE.get())
        self.assertTrue(all(lane.process is None for lane in scope.lanes))

    def test_stall_and_malformed_reply(self):
        """Kill stalled or misaligned helpers and allow a fresh process for the next call."""
        with ocr.scene_sessions():
            scope = ocr.ACTIVE.get()
            for bad in ("stall", "malformed"):
                self.assertIsNone(scope.read(bad, ["x"], monotonic()+.2))
            self.assertEqual(scope.read(self.helper, ["ok"], monotonic()+2), ["ok"])
            self.assertEqual(sum(lane.errors for lane in scope.lanes), 2)
