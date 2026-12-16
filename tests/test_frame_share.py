"""Validate the frame handoff between FFmpeg and both kinds of geometry workers."""
from importlib.util import find_spec
import json
import mmap
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from time import perf_counter
import unittest
from unittest.mock import patch

from voice_studio import runtime_policy
from voice_studio.core.analysis_cancel import AnalysisCancelled
from voice_studio.model_manager import ModelManager, Plan
from voice_studio.vision import frame_share, geometry_resident, geometry_reuse, geometry_track
from voice_studio.vision.geometry_frame_pipe import geometry_frame_command, geometry_frame_pipe
from voice_studio.vision.shared_frames import shared_frames


@unittest.skipUnless(os.name == "posix" and shutil.which("ffmpeg") and find_spec("cv2"),
                     "requires POSIX and the vision runtime")
class FrameShareTests(unittest.TestCase):
    """Compare real decoded bytes, process cleanup and the guarded fallback."""

    def setUp(self):
        """Build a private FFmpeg source whose rows need not be page aligned."""
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.plan = [dict(sourceFrame=i, timeMs=40*i) for i in (0, 2, 4, 5)]
        self.inputs = ["-f", "lavfi", "-i", "testsrc2=size=322x202:rate=25:duration=1"]
        self.command = geometry_frame_command(self.inputs, self.folder, self.plan, 1440)
        self.request = dict(samples=self.plan, sourceSize=(322,202), frameCommand=self.command,
                            geometry=True, rhythm=False)
        self.enterContext(patch.dict(os.environ, AG_MEDIA_PILOT="1", AG_MEDIA_FRAME_SHARE="1",
                                     AG_MEDIA_REUSE_GEOMETRY="1", AG_MEDIA_SHARED_DECODE="1"))
        self.run_state = runtime_policy.Upload(perf_counter(), "test", allowed={"frames"})
        self.addCleanup(runtime_policy._CURRENT.reset, runtime_policy._CURRENT.set(self.run_state))

    def test_byte_exact_views(self):
        """Keep all frames alive past decoder exit without overwrites or user-space copies."""
        import numpy as np

        def keep_all(request, read, workers):
            """Hold on to each mapped view until the anonymous descriptor has closed."""
            return [read(i) for i in range(len(request["samples"]))]

        frames = frame_share.measure(self.folder, self.request, 2, keep_all)
        with geometry_frame_pipe(self.command, 1440) as read:
            for index, frame in enumerate(frames):
                self.assertIsInstance(frame.base, mmap.mmap)
                self.assertFalse(frame.flags.writeable)
                self.assertFalse(frame.flags.owndata)
                self.assertTrue(np.array_equal(frame, read(index)))
        self.assertEqual({f.name for f in self.folder.iterdir()},
                         {"geometry-frames.filter", frame_share.RECEIPT})

    def test_cancel_does_not_publish(self):
        """Cancel after a live view and ensure the producer and temporary file are released."""
        def cancel(request, read, workers):
            """Fail in the processing stage while later frames can still be in flight."""
            read(0)
            raise AnalysisCancelled()

        with self.assertRaises(AnalysisCancelled):
            frame_share.measure(self.folder, self.request, 1, cancel)
        self.assertEqual([f.name for f in self.folder.iterdir()], ["geometry-frames.filter"])

    def test_recover_short_read(self):
        """Unexpected EOF triggers a complete retry over the original PPM path."""
        descriptor = self.folder / "geometry.json"
        descriptor.write_text(json.dumps(self.request))
        expected = geometry_track.run(self.folder)
        descriptor.write_text(json.dumps(dict(self.request, frameShare=True)))
        (self.folder / frame_share.RECEIPT).write_text(str(len(self.plan)))
        with patch.object(frame_share, "mapped_command", return_value=[shutil.which("true")]):
            self.assertEqual(geometry_track.run(self.folder), expected)
        frame_share.report(self.folder, self.request)
        self.assertEqual(self.run_state.rejected, {"frames"})
        self.assertFalse(self.run_state.applied)

    def test_worker_failure_recovers_with_png(self):
        """If both mapped and pipe readers fail, preserve the PNG measurement fallback."""
        expected = [{"timeMs": 0}]
        with patch.object(frame_share, "offer", return_value=True), \
                patch.object(geometry_track, "run_worker", side_effect=[ValueError(), expected]), \
                patch.object(geometry_track, "decode_samples") as decode, \
                self.assertLogs(geometry_track.__name__, level="WARNING"):
            rows = geometry_track.measure_window_frames(self.inputs, self.folder, self.plan, self.request)
        self.assertEqual(rows, expected)
        self.assertTrue(decode.call_args.kwargs["lossless"])
        self.assertEqual(self.run_state.rejected, {"frames"})

    def test_budget_and_dimensions(self):
        """Reject mismatched clocks, shifted raster sizes and requests outside the RAM envelope."""
        source = self.folder / "source"
        source.touch()
        shared = self.folder / "shared-frames.mkv"
        shared.touch()
        inputs = geometry_track.scene_source_inputs(shared, "matroska")
        with geometry_reuse.geometry_scope(source, True):
            geometry_reuse.remember_shared(source, shared, [0], size=(322,202))
            geometry_reuse.remember_clock(inputs, [(0,0)], [])
            self.assertTrue(frame_share.offer(inputs, self.folder, self.request, 1440))
            wrong = dict(self.request, sourceSize=(202,322))
            self.assertFalse(frame_share.offer(inputs, self.folder, wrong, 1440))
            self.assertFalse(frame_share.offer(inputs[1:], self.folder, self.request, 1440))
            with patch.dict(os.environ, VOICE_MEMORY_MIB="1"):
                self.assertFalse(frame_share.offer(inputs, self.folder, self.request, 1440))
            with patch.dict(os.environ, AG_MEDIA_FRAME_SHARE="0"):
                self.assertFalse(frame_share.offer(inputs, self.folder, self.request, 1440))
            shared.write_bytes(b"changed")
            self.assertFalse(frame_share.offer(inputs, self.folder, self.request, 1440))

    def test_resident_frame_share(self):
        """Run the installed vision worker twice and compare all reported geometry measurements."""
        if not shutil.which("ffprobe") or shutil.disk_usage(self.folder).free < 5*1024**3:
            self.skipTest("shared decoder prerequisites unavailable")
        encoders = subprocess.check_output(["ffmpeg", "-hide_banner", "-encoders"], stderr=subprocess.DEVNULL)
        if b"libx264 " not in encoders:
            self.skipTest("requires libx264")
        source = self.folder / "clip.mp4"
        subprocess.run(["ffmpeg", "-v", "error", *self.inputs, "-c:v", "libx264",
                        "-threads:v", "1", str(source)], check=True)
        worker = geometry_resident.GeometryWorker()
        manager = ModelManager()
        self.addCleanup(manager.close_idle)
        self.enterContext(patch.object(geometry_resident,"WORKER",worker))
        self.enterContext(patch.object(geometry_resident,"MANAGER",manager))
        self.enterContext(patch.object(manager,"plan",return_value=Plan(12,16384,4096,2,True,False)))
        formats = "mov,matroska"
        with geometry_reuse.geometry_scope(source, True), patch.dict(os.environ, AG_MEDIA_GEOMETRY_RESIDENT="1"):
            target = shared_frames(source, self.folder, formats)
            self.assertNotEqual(target, source)
            inputs = geometry_track.scene_source_inputs(target,formats)
            frames, cuts = geometry_track.scan_frames(inputs,self.folder)
            geometry_reuse.remember_clock(inputs,frames,cuts)
            args = source,formats,(0,None),set(),{},72,True,True,(322,202)
            # Keep the worker environment constant across release cohorts.
            self.run_state.allowed.clear()
            expected = geometry_track.analyze_window(*args)
            self.run_state.allowed.add("frames")
            self.assertTrue(expected[0])
            self.assertFalse(self.run_state.applied)
            child = worker.child
            self.assertIsNotNone(child)
            self.assertEqual(geometry_track.analyze_window(*args),expected)
            self.assertIs(worker.child,child)
            self.assertEqual(self.run_state.applied, {"frames"})
            self.assertFalse(self.run_state.rejected)
        self.assertFalse(target.exists())
