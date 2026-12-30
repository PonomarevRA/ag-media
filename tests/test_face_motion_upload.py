"""Verify opt-in behavior of the ordinary Studio upload without loading real weights."""

from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import Mock, patch

from voice_studio.app import http_analysis, media_pipeline
from voice_studio.core.analysis_cancel import AnalysisCancelled
from voice_studio.vision import face_motion


class VideoLayerOptions(TestCase):
    def test_rerun_is_explicit_and_rejects_non_video_input(self):
        """Keep the existing empty-selection upload distinct from a targeted rerun."""
        handler = Mock()
        query = {"face_contours": ["1"], "selected_stages": [""]}
        http_analysis.transcribe_upload(handler, query, "ru", clip=True)
        self.assertNotIn("contours_only", handler.receive_media.call_args.kwargs)
        with self.assertRaises(ValueError):
            http_analysis.transcribe_upload(handler, {**query, "contours_only": ["1"]}, "ru", clip=False)
        with (patch.object(media_pipeline, "probe_source", return_value={"kind": "audio"}),
              patch.object(face_motion, "preview_contours") as worker, self.assertRaises(ValueError)):
            media_pipeline.analyze_contours(Path("/tmp"), Path("/tmp/fixture"), lambda _: None)
        worker.assert_not_called()

    def test_only_media_upload_uses_explicit_contours_flag(self):
        """Neither the gaze flag nor a non-video request turns on dense masks."""
        for query, clip, expected in [({}, True, False), ({"gaze": ["1"]}, True, False),
                                      ({"face_contours": ["1"]}, False, False),
                                      ({"face_contours": ["1"]}, True, True)]:
            with self.subTest(query=query, clip=clip):
                handler = Mock()
                http_analysis.transcribe_upload(handler, query, "en", clip=clip)
                self.assertIs(handler.receive_media.call_args.kwargs["face_contours"], expected)

    def test_ordinary_analysis_preserves_transcript_and_does_not_need_gaze(self):
        """Reuse the upload, keep results on the final report, and avoid a second client request."""
        layer = {"status": "ok", "frames": [{"timeMs": 0, "endMs": 100}]}
        for kind, enabled in [("audio", True), ("video", False), ("video", True)]:
            metadata = {"kind": kind, "hasAudio": True, "durationMs": 600}
            called = enabled and kind == "video"
            events = []
            with (self.subTest(kind=kind, enabled=enabled),
                  patch.object(media_pipeline, "probe_source", return_value=metadata),
                  patch.object(media_pipeline, "transcribe_media", return_value={"text": "hello"}) as transcript,
                  patch.object(face_motion, "preview_contours", return_value=layer) as preview):
                report = media_pipeline.transcribe_uploaded_media(
                    Path("/tmp"), "en", Path("/tmp/clip.mp4"), face_contours=enabled, emit=events.append)
                self.assertEqual(report["text"], "hello")
                self.assertNotIn("face_contours", transcript.call_args.kwargs)
                self.assertEqual(preview.called, called)
                self.assertEqual(report.get("faceMotion"), layer if called else None)
                states = [event["state"] for event in events if event["stage"] == "face-motion"]
                self.assertEqual(states, ["running", "done"] if called else [])

    def test_missing_runtime_is_local_to_layer_but_cancellation_propagates(self):
        """A failed optional operation cannot break the transcript or swallow cancellation."""
        meta = {"streams": [{"kind": "video", "startMs": 0}]}
        with patch.object(face_motion, "_stream_video", side_effect=ValueError("bad frame")):
            self.assertEqual(face_motion.preview_contours("clip", meta, "/tmp")["status"], "unavailable")
        with patch.object(face_motion, "_stream_video", side_effect=AnalysisCancelled), self.assertRaises(AnalysisCancelled):
            face_motion.preview_contours("clip", meta, "/tmp")

    def test_full_upload_gives_one_stream_to_worker_and_cancellation_removes_partial_data(self):
        """No 60-second cutoff, global list of frames, or surviving half-written DB."""
        meta = {"durationMs": 80000, "streams": [
            {"kind": "video", "startMs": 0, "width": 320, "height": 180, "durationMs": 80000}]}
        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(face_motion, "mediapipe_interpreter", return_value=("python", None)),
              patch.object(face_motion, "read_frames") as manual,
              patch.object(face_motion, "infer", side_effect=AnalysisCancelled) as run):
            source = Path(tmp) / "clip"
            source.write_bytes(b"source")
            with self.assertRaises(AnalysisCancelled):
                face_motion.preview_contours(source, meta, tmp)
            request = run.call_args.args[1]
            manual.assert_not_called()
            self.assertNotIn("frames", request)
            self.assertEqual(request["stream"]["info"]["endMs"], 80000)
            self.assertFalse(any((Path(tmp) / "face-motion-v1").iterdir()))
        for key in ("preview", "stream", "database", "allow_long", "byte_limit"):
            with self.assertRaises(ValueError):
                face_motion.validate_options({"startMs": 0, key: True})
