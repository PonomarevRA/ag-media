"""Beta video calls stay local and preserve requested modalities, media identity and timing."""

from base64 import b64decode
from contextlib import nullcontext
from io import BytesIO
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
import wave

from adapters.ag_media_video import handle_video_call


class ClientVideoTests(TestCase):
    def setUp(self):
        """Provide a trusted mapping and spy on every request to the renderer."""
        self.store = Mock()
        self.store.database.return_value = nullcontext()
        self.store.manifest.return_value = {"kind": "video", "durationMs": 5000,
                                            "frameSize": [1920, 1080], "source": {}}
        self.call = {"type": "video_read_call", "execution": "client", "call_id": "read-123",
                     "video_id": "video", "status": "completed", "modalities": ["frames"],
                     "frames": {"fps": 2}, "start_seconds": .2, "end_seconds": 1.2}
        png = b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=")
        self.render = Mock(return_value=({"samples": [
            {"actualMs": 213.5, "imageIndex": 0}, {"actualMs": 710, "imageIndex": 1}]},
            [png, png], None))
        module = SimpleNamespace(read_media=self.render)
        replacement = patch.dict("sys.modules", {"voice_studio.graph.media_video": module})
        replacement.start()
        self.addCleanup(replacement.stop)

    def invoke(self, **overrides):
        """Execute one call as if it were received from a client-side tool loop."""
        return handle_video_call(self.store, {"video": "pinned"}, {**self.call, **overrides})

    def test_uniform_crop_and_actual_times(self):
        """Keep decoded frame PTS, normalize pixel coordinates and forward FPS unchanged."""
        result = self.invoke(frames={"fps": 2, "crop": {"x": 480, "y": 0, "width": 960, "height": 540}})
        self.assertEqual(result["type"], "video_read_call_output")
        self.assertEqual(result["call_id"], "read-123")
        self.assertEqual([frame["timestamp_seconds"] for frame in result["output"]["frames"]], [.2135, .71])
        self.assertNotIn("audio", result["output"])
        self.render.assert_called_once_with(self.store, "pinned", 200, 1200, fps=2, modalities=["frames"],
                                            selection="uniform", max_side=768, region=[.25, 0, .5, .5])

    def test_missing_last_sample(self):
        """A missing final timestamp requires an explicit diagnostic, not partial success."""
        self.render.return_value[0]["unavailableMs"] = [1199]
        self.assertIsInstance(self.invoke()["output"], str)

    def test_audio_only(self):
        """Audio reads must not disclose frames, and must start on the requested clock."""
        payload = BytesIO()
        with wave.open(payload, "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", "NONE"))
            stream.writeframes(bytes(32000))
        self.render.return_value = ({}, [], payload.getvalue())
        output = self.invoke(modalities=["audio"], frames=None)["output"]
        self.assertEqual(set(output), {"audio"})
        self.assertEqual(output["audio"]["start_seconds"], .2)
        self.assertTrue(output["audio"]["audio_url"].startswith("data:audio/wav;base64,"))

    def test_unbound_and_unsupported(self):
        """Invalid requests cannot switch snapshots or silently fall back to fewer frames."""
        with self.assertRaises(ValueError):
            self.invoke(execution="server")
        with self.assertRaises(ValueError):
            self.invoke(status="in_progress")
        self.assertIsInstance(self.invoke(video_id="../pinned")["output"], str)
        self.store.database.assert_not_called()
        for overrides in ({"frames": {"fps": 15}, "end_seconds": 4}, {"frames": {"fps": False}},
                          {"start_seconds": .0004}, {"compression": 1.4}, {"modalities": []},
                          {"frames": {"fps": 1, "crop": {"x": 2, "y": 0, "width": 1920, "height": 1}}}):
            self.assertIsInstance(self.invoke(**overrides)["output"], str)
        self.render.assert_not_called()

    def test_bad_pts_and_decoder_errors_return_sanitized_diagnostics(self):
        """No media or local path should escape if timing or decoding fails."""
        self.assertIsInstance(self.invoke(frames={"fps": 2, "size": {"width": 640, "height": 360}})["output"], str)
        self.render.return_value[0]["samples"][1]["actualMs"] = 213.5
        self.assertIsInstance(self.invoke()["output"], str)
        self.render.side_effect = ValueError("/private/path")
        self.assertNotIn("/private/path", self.invoke()["output"])

    def test_server_compression_and_silent_video(self):
        """Server compression must not change the local schedule or fabricate audio."""
        with patch("adapters.ag_media_video._metadata", return_value={"has_audio": False}):
            output = self.invoke(compression=.05, modalities=["frames", "audio"])["output"]
        self.assertEqual(len(output["frames"]), 2)
        self.assertNotIn("audio", output)
        self.assertEqual(self.render.call_args.kwargs["fps"], 2)

    def test_metadata_uses_display_size_and_source_rate(self):
        """Use rotated display coordinates and the probed rational frame rate."""
        raw = b'{"streams":[{"codec_type":"video","width":1080,"height":1920,"avg_frame_rate":"30000/1001","side_data_list":[{"rotation":90}]},{"codec_type":"audio"}]}'
        with patch("adapters.ag_media_video.checked_source", return_value="/trusted/source"), \
                patch("adapters.ag_media_video.subprocess.check_output", return_value=raw):
            result = self.invoke(type="video_metadata_call")
        self.assertEqual(result["type"], "video_metadata_call_output")
        self.assertEqual(result["output"], {"duration_seconds": 5, "width": 1920, "height": 1080,
                                           "source_fps": 30000 / 1001, "has_audio": True})
        self.render.assert_not_called()
