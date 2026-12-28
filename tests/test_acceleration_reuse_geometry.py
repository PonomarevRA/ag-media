"""Verify upload-scoped frame and native-clock reuse at the geometry boundary."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from voice_studio.core.analysis_cancel import AnalysisCancelled
from voice_studio.mod_runtime import submit_with_context
from voice_studio.vision import geometry_reuse as reuse
from voice_studio.vision import geometry_track as geometry
from voice_studio.vision.geometry_frame_pipe import geometry_frame_command
from voice_studio.vision.scene.selection import scene_source_inputs
from voice_studio.vision.shared_frames import shared_frames


FORMATS = "mov,matroska"


class GeometryReuse(unittest.TestCase):
    """Use a private clip and detect accidental fallback to the compressed file."""

    def setUp(self):
        """Keep scopes isolated even when the environment opts out by default."""
        self.enterContext(patch.dict(os.environ, AG_MEDIA_PILOT="1", AG_MEDIA_SHARED_DECODE="1",
                                     AG_MEDIA_REUSE_GEOMETRY="1"))
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.source = self.work / "clip.mp4"
        self.source.touch()
        self.frames = [(0, 0), (1, 33), (2, 67)]
        self.args = FORMATS, (0, None), set(), {}, 72, True, True, (64, 48)

    def store(self, points=(0, 1/30, 2/30)):
        """Simulate a decode worker that has already verified the raw file."""
        folder = reuse.frame_directory(self.source, self.work)
        target = folder / "shared-frames.mkv"
        target.touch()
        reuse.remember_shared(self.source, target, points)
        reuse.remember_clock(scene_source_inputs(target, FORMATS), self.frames, [])
        return target

    def test_activity_reuses_the_video_endpoint_across_a_probe_timeout(self):
        """A longer audio tail must not invalidate the nine previously prepared video windows."""
        from voice_studio.vision.video_activity_chunks import activity_windows
        from voice_studio.vision.video_revolver import probe_video

        target = self.work / "shared-frames.mkv"
        target.touch()
        timeout = subprocess.TimeoutExpired("ffprobe", 10)
        with patch("voice_studio.vision.video_revolver.analysis_check_output", side_effect=timeout) as probe:
            with reuse.geometry_scope(self.source, True):
                reuse.remember_shared(self.source, target, [0, 1 / 30], video_end_ms=83867)
                video, end = probe_video(target, FORMATS, timing=True)
                self.assertTrue(video)
                self.assertEqual(list(activity_windows(end or 83895)), list(activity_windows(83867)))
                self.assertNotEqual(list(activity_windows(83895)), list(activity_windows(83867)))
                probe.assert_not_called()
                self.assertIsNone(reuse.verified_video_end(self.source))
                target.write_bytes(b"changed")
                self.assertEqual(probe_video(target, FORMATS, timing=True), (None, None))
                probe.assert_called_once()
                reuse.remember_shared(self.source, target, [0], video_end_ms=83867)
                self.source.write_bytes(b"replaced")
                self.assertIsNone(reuse.verified_video_end(target))
            self.assertIsNone(reuse.verified_video_end(target))

    def test_worker_lifetime_and_cancellation(self):
        """The parent sees the file after the decode worker exits, then always releases it."""
        with self.assertRaises(AnalysisCancelled), reuse.geometry_scope(self.source, True):
            with ThreadPoolExecutor(1) as pool:
                raw = submit_with_context(pool, self.store).result()
            path, clock = reuse.geometry_input(self.source, FORMATS)
            self.assertEqual((path, clock), (raw, (tuple(self.frames), ())))
            self.assertTrue(path.is_file())
            with patch.object(geometry, "measure_samples", side_effect=AnalysisCancelled) as read:
                try:
                    geometry.analyze_window(self.source, *self.args)
                finally:
                    self.assertEqual(read.call_count, 1)
        self.assertFalse(raw.exists())
        self.assertEqual(reuse.geometry_input(self.source, FORMATS), (self.source, None))

    def test_scope_and_identity(self):
        """A different request, replacement file or seek must not see the same clock."""
        with reuse.geometry_scope(self.source, True):
            raw = self.store()
            with reuse.geometry_scope(self.source, True):
                self.assertEqual(reuse.geometry_input(self.source, FORMATS), (self.source, None))
            self.assertEqual(reuse.geometry_input(self.source, "mov"), (self.source, None))
            with patch.object(geometry, "measure_samples", return_value=([], [])) as read:
                geometry.analyze_window(self.source, FORMATS, (0, 500), *self.args[2:])
                self.assertEqual(read.call_args.args[0], self.source)
                self.assertFalse(read.call_args.kwargs)
            raw.write_bytes(b"changed")
            self.assertEqual(reuse.geometry_input(self.source, FORMATS), (self.source, None))
        with reuse.geometry_scope(self.source, True):
            self.store()
            self.source.write_bytes(b"changed")
            self.assertEqual(reuse.geometry_input(self.source, FORMATS), (self.source, None))

    def test_clock_rounding_and_short_scan(self):
        """Reject ambiguous half-ms timestamps and an incomplete or shifted scene scan."""
        for points in [(0, .0335, .067), (0, .033), (0, .033, .066)]:
            with self.subTest(points=points), reuse.geometry_scope(self.source, True):
                self.store(points)
                self.assertEqual(reuse.geometry_input(self.source, FORMATS), (self.source, None))

    def test_clock_only_and_opt_out(self):
        """Even when raw storage is unavailable, an exact native scan can be reused."""
        with reuse.geometry_scope(self.source, True):
            cuts = [2]
            reuse.remember_clock(scene_source_inputs(self.source, FORMATS), self.frames, cuts)
            cuts.clear()
            self.assertEqual(reuse.geometry_input(self.source, FORMATS), (self.source, (tuple(self.frames), (2,))))
        with patch.dict(os.environ, AG_MEDIA_REUSE_GEOMETRY="0"), reuse.geometry_scope(self.source, True):
            self.assertEqual(reuse.frame_directory(self.source, self.work), self.work)
            reuse.remember_clock(scene_source_inputs(self.source, FORMATS), self.frames, [])
            self.assertEqual(reuse.geometry_input(self.source, FORMATS), (self.source, None))

    def test_failed_shared_read_retries_original(self):
        """Discard failed measurements and their clock before retrying once."""
        expected = ([{"timeMs": 0}], [])
        with reuse.geometry_scope(self.source, True):
            raw = self.store()
            with patch.object(geometry, "measure_samples", side_effect=[OSError(), expected]) as read:
                self.assertEqual(geometry.analyze_window(self.source, *self.args), expected)
                self.assertEqual([call.args[0] for call in read.call_args_list], [raw, self.source])
                self.assertIsNotNone(read.call_args_list[0].kwargs["clock"])
                self.assertFalse(read.call_args_list[1].kwargs)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg")
    def test_lossless_geometry_pipe(self):
        """Compare real PPM bytes, final editor cuts and sample pairs with a fresh decode."""
        encoders = subprocess.check_output(["ffmpeg", "-hide_banner", "-encoders"], stderr=subprocess.DEVNULL)
        if b"libx264 " not in encoders:
            self.skipTest("requires libx264")
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=64x48:r=30:d=2",
                        "-c:v", "libx264", "-threads:v", "1", "-y", str(self.source)], check=True)
        args = FORMATS, (0, None), {700}, *self.args[3:]

        def pixels(inputs, folder, plan, request):
            """Bypass model inference only, preserving the actual geometry extraction."""
            cmd = geometry_frame_command(inputs, folder, plan, geometry.MAX_GEOMETRY_FRAME_SIDE)
            return plan, subprocess.check_output(cmd, timeout=15)

        with patch.object(geometry, "measure_window_frames", side_effect=pixels):
            expected = geometry.analyze_window(self.source, *args)
            with reuse.geometry_scope(self.source, True), tempfile.TemporaryDirectory() as work:
                raw = shared_frames(self.source, Path(work), FORMATS)
                if raw == self.source and shutil.disk_usage(work).free < 5 * 1024**3:
                    self.skipTest("frame store requires scratch space")
                self.assertNotEqual(raw, self.source)
                inputs = scene_source_inputs(raw, FORMATS)
                frames, cuts = geometry.scan_frames(inputs, Path(work))
                reuse.remember_clock(inputs, frames, cuts)
                self.assertEqual(reuse.geometry_input(self.source, FORMATS)[0], raw)
                with patch.object(geometry, "scan_frames", side_effect=AssertionError("repeated scan")):
                    measured = geometry.analyze_window(self.source, *args)
                self.assertEqual(measured, expected)
                self.assertIn(700, measured[1])
            self.assertFalse(raw.exists())
