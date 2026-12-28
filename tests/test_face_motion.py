"""Verify opt-in source, frame-clock, continuity, and public MCP/HTTP contracts."""

from contextlib import contextmanager
import json
from pathlib import Path
from shutil import which
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

from voice_studio.app.http_analysis import face_motion
from voice_studio.vision import face_motion as service
from voice_studio.vision.face_motion_tracks import Tracks


def face(x, opening=.1):
    """Construct a single measurable synthetic observation."""
    return {"box": [x, .2, .28, .4], "metrics": {"mouthOpen": opening}, "masks": {}}


class RequestedMotion(unittest.TestCase):
    def test_reject_before_decode(self):
        """Bound every expensive dimension and disallow HTTP path or worker overrides."""
        cases = [{}, {"startMs": True}, {"maxFrames": 91}, {"maxFaces": 5}, {"durationMs": 3001},
                 {"durationMs": 0}, {"region": [0, 0, 1, 1.01]}, {"parts": []}, {"parts": ["leftEye"]*2},
                 {"parts": ["head"]}, {"parts": [None]}, {"detail": "raw"}, {"file_path": "/tmp/file"},
                 {"model": "elsewhere"}, {"region": [0, 0, .1, float('nan')]}]
        for case in cases:
            with self.subTest(case=case), self.assertRaises(ValueError):
                service.validate_options({"startMs": 0, **case} if case else {})
        with self.assertRaises(ValueError):
            service.measure_video("relative.mp4", {"startMs": 0})

    def test_explicit_upload_only(self):
        """A web request can operate exclusively on the received media bytes."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"media"
            path.write_bytes(b'fixture')
            handler = Mock()

            @contextmanager
            def uploaded(*, overlay):
                """Expose the in-memory upload fixture through the overlay route."""
                self.assertTrue(overlay)
                yield path, {"startMs": 120}
            handler.uploaded_media = uploaded
            with patch.object(service, "measure_video", return_value={"frames": []}) as run:
                face_motion(handler)
                run.assert_called_once_with(path, {"startMs": 120})
                handler.reply.assert_called_once_with(200, {"frames": []})

    def test_unavailable_without_runtime_and_no_decode(self):
        """Report missing dependencies before decoding any video frames."""
        with tempfile.NamedTemporaryFile() as media:
            media.write(b"fixture")
            media.flush()
            with patch.object(service, "mediapipe_interpreter", return_value=(None, None)), \
                    patch.object(service, "read_frames") as read:
                answer = service.measure_video(media.name, {"startMs": 0})
                self.assertEqual(answer["status"], "unavailable")
                read.assert_not_called()

    def test_no_audio_only_or_out_of_stream(self):
        """Reject requests outside the usable video stream."""
        with self.assertRaises(ValueError):
            service._video_window({"streams": [{"kind": "audio"}]}, 12, 4)
        item = dict(kind="video", width=160, height=90, startMs=100, durationMs=200)
        meta = {"streams": [item], "durationMs": 500}
        self.assertEqual(service._video_window(meta, 202, 1000)[1], 300)
        for stamp in [0, 300, 400]:
            with self.assertRaises(ValueError):
                service._video_window(meta, stamp, 10)

    def test_source_modified_during_inference(self):
        """Prevent an edited source from receiving an earlier mask result."""
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)/"source"
            source.write_bytes(b'before')
            def mutate(*args, **kwargs):
                """Simulate an external edit while the worker is running."""
                source.write_bytes(b'changed!')
                return {"status": "ok", "frames": []}
            with patch.object(service, "mediapipe_interpreter", return_value=("python", None)), \
                    patch.object(service, "probe_source"), \
                    patch.object(service, "_video_window", return_value=({"startMs": 0, "width": 10, "height": 10}, 10)), \
                    patch.object(service, "read_frames", return_value=([], None)), \
                    patch.object(service, "infer", side_effect=mutate), self.assertRaisesRegex(ValueError, "изменилось"):
                service.measure_video(source, {"startMs": 0})

    def test_adjacent_motion_only(self):
        """Correctly match reordered faces and reset prior evidence for gaps, cuts and ambiguous pairs."""
        t = Tracks()
        a, b = face(.1), face(.6)
        t.attach([a, b], 100)
        self.assertIsNone(a['motion'])
        right, left = face(.62), face(.11, .3)
        t.attach([right, left], 133)
        self.assertEqual(right['trackId'], b['trackId'])
        self.assertEqual(left['trackId'], a['trackId'])
        self.assertEqual(left['motion']['dtMs'], 33)
        self.assertAlmostEqual(left['motion']['delta']['mouthOpen'], .2)
        t.attach([], 166)
        for at, cut in [(199, False), (232, True), (500, False)]:
            f = face(.1)
            t.attach([f], at, cut=cut)
            self.assertIsNone(f["motion"])
        ambiguous = [face(.095), face(.105)]
        t.attach(ambiguous, 533)
        self.assertEqual([r['motion'] for r in ambiguous], [None, None])

    @unittest.skipUnless(which("ffmpeg") and which("ffprobe"), "FFmpeg not installed")
    def test_native_timing_pages_and_held_frame(self):
        """Non-aligned windows include the frame already visible at the cursor, once only."""
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            clip = folder / "clock.mp4"
            subprocess.run(["ffmpeg","-nostdin","-v","error","-f","lavfi","-i",
                            "testsrc2=s=128x96:r=2:d=3","-c:v","mpeg4",str(clip)],check=True,timeout=15)
            frames, resume = service.read_frames(clip,folder,0,850,2345,2)
            self.assertEqual([(f['timeMs'],f['endMs']) for f in frames], [(500,1000),(1000,1500)])
            self.assertEqual(resume,1500)
            more, resume = service.read_frames(clip,folder,0,resume,2345,2)
            self.assertEqual([(f['timeMs'],f['endMs']) for f in more], [(1500,2000),(2000,2345)])
            self.assertIsNone(resume)


class AgentQueries(unittest.IsolatedAsyncioTestCase):
    async def test_registered_tool_and_bounded_contract(self):
        """Test the registered schema, transport, search and default pagination."""
        from voice_studio.mcp.voice_mcp import build_server, StudioClient
        from voice_studio.mcp.voice_catalog import read_catalog
        from voice_studio.mcp import face_motion_mcp
        from mcp.server.fastmcp.exceptions import ToolError

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            server = build_server(StudioClient(1,root/"out"),studio_root=root/"studio")
            catalog = await read_catalog(server, category="face",query="губы")
            entry = next(x for x in catalog["tools"] if x["name"]=="media_face_motion")
            self.assertEqual(entry["scope"],"source-video")
            args = {"file_path": str(root/"clip.mp4"), "start_ms": 30, "parts": ["lips"]}
            with patch.object(face_motion_mcp, "measure_video",return_value={"frames": [],"status":"no-faces"}) as run:
                result = await server.call_tool("media_face_motion", args)
                payload = result[1] if isinstance(result, tuple) else json.loads(result[0].text)
                self.assertEqual(payload["status"],"no-faces")
                self.assertEqual(run.call_args.args[1]["parts"],["lips"])
                self.assertEqual(run.call_args.args[1]["maxFrames"],8)
                with self.assertRaises(ToolError):
                    await server.call_tool("media_face_motion", {**args, "max_frames": 91})
                self.assertEqual(run.call_count,1)
