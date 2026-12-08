"""Check progressive analysis ordering and backward-compatible NDJSON completion."""

from contextlib import nullcontext
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
import wave

from voice_studio.graph.media_analysis_revolver import AnalysisRevolver
from voice_studio.graph.media_graph_ingest import SPEECH_WINDOW_MS, analyze_windows, compact_graph_publisher
from voice_studio.speech.media_transcript import transcribe_media
from voice_studio.app.server import Handler
from voice_studio.mods import ModExecutionError
from voice_studio.speech import media_transcript
from voice_studio.vision import video_scene


def pcm_fixture(path):
    """Write one second of PCM for a deterministic recognition stub."""
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        audio.writeframes(bytes(32000))


class ProgressiveAnalysisTests(TestCase):
    def test_optional_person_worker_failure_does_not_stop_scene(self):
        """A replacement worker error reports its own stage and preserves object analysis."""
        events = []
        evidence = {"timeline": {"frames": [[1]]}}
        result = {"status": "ok", "frames": []}
        with patch.dict("os.environ", {"VOICE_VIDEO_PARALLEL": "0"}), \
                patch.object(media_transcript, "preview_people", side_effect=ModExecutionError("broken worker")), \
                patch.object(media_transcript, "review_scene", return_value=result), \
                self.assertLogs(media_transcript.__name__, level="ERROR"):
            scene = media_transcript.analyze_detail_layers(
                None, None, evidence, body=True, gaze=True, scene=True, object_sampling="basic", emit=events.append)
        self.assertIs(scene, result)
        self.assertEqual(evidence["personLayer"]["status"], "failed")
        self.assertEqual([(event["stage"], event["state"]) for event in events], [
            ("person-layer", "running"), ("person-layer", "failed"), ("scene", "running"), ("scene", "done")])
        self.assertIn("Остальные этапы продолжатся", events[1]["reason"])

    def test_experimental_languages_are_routed_only_for_clip_uploads(self):
        """The full recording assembled by live capture keeps the existing language policy."""
        handler = Mock()
        handler.request_scope.return_value = nullcontext(True)
        handler.language.side_effect = lambda query, **options: Handler.language(handler, query, **options)
        handler.transcription_language.side_effect = (
            lambda query, fallback, **options: Handler.transcription_language(handler, query, fallback, **options)
        )
        handler.path = "/api/transcribe-media?lang=ru&speech_lang=ps"
        Handler.do_POST(handler)
        self.assertEqual(handler.receive_media.call_args.args, ("ps",))
        self.assertTrue(handler.receive_media.call_args.kwargs["clip_languages"])
        self.assertEqual(handler.receive_media.call_args.kwargs["object_sampling"], "small-detail")

        handler.path = "/api/transcribe-media?lang=en&speech_lang=default"
        Handler.do_POST(handler)
        self.assertEqual(handler.receive_media.call_args.args, (None,))
        self.assertTrue(handler.receive_media.call_args.kwargs["clip_languages"])

        handler.receive_media.reset_mock()
        handler.path = "/api/transcribe-capture?lang=ru&speech_lang=ps"
        with self.assertRaisesRegex(ValueError, "русский или английский"):
            Handler.do_POST(handler)
        handler.receive_media.assert_not_called()

        handler.path = "/api/transcribe-capture?lang=ru&speech_lang=auto&speakers=1"
        Handler.do_POST(handler)
        self.assertEqual(handler.receive_media.call_args.args, ("auto",))
        self.assertFalse(handler.receive_media.call_args.kwargs["clip_languages"])
        self.assertTrue(handler.receive_media.call_args.kwargs["speakers"])

    def test_speech_audio_and_objects_are_published_in_order_with_one_decode(self):
        """Keep the ordinary final result and do not re-run ASR while publishing layers."""
        order = []
        published = {}
        audio_detail = {"audioLayers": [{"kind": "music", "startMs": 0, "endMs": 1000}]}
        cup = {"label": "cup", "box": [.1, .2, .1, .15], "score": .91}
        scene_preview = {"status": "partial", "frameChanges": {"rows": [{"startMs": 200}]}}
        scene_detail = {"status": "ok", "frames": [{"timeMs": 0, "objects": [cup], "text": []}]}

        def publish(phase, report):
            order.append(phase)
            published[phase] = deepcopy(report)

        def decode(command, **kwargs):
            pcm_fixture(Path(command[-1]))

        def classify(*args):
            self.assertEqual(order, ["base"])
            self.assertIn("фраза", published["base"]["srt"])
            self.assertNotIn("audioLayers", published["base"])
            return audio_detail

        def scene(*args, **kwargs):
            self.assertEqual(order, ["base", "audio"])
            kwargs["publish_preview"](scene_preview)
            return {**scene_detail, "shotColors": [{"startMs": 0, "average": "#123456", "sampleCount": 1}]}

        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "media").write_bytes(b"source fixture")
            with patch('voice_studio.speech.media_transcript.audio_offset', return_value=0), \
                    patch('voice_studio.speech.media_transcript.ffmpeg', side_effect=decode) as ffmpeg, \
                    patch('voice_studio.speech.media_transcript.recognize_and_diarize',
                          return_value=([{"text": "фраза", "offsets": {"from": 0, "to": 500}}], "ru", [], None)
                          ) as recognize, \
                    patch('voice_studio.speech.media_transcript.analyze_audio_scene', side_effect=classify) as audio, \
                    patch('voice_studio.speech.media_transcript.review_scene', side_effect=scene) as video:
                final = transcribe_media(root, "ru", root / "media", scene=True, publish=publish)
        self.assertEqual(order, ["base", "audio", "scene-preview", "scene"])
        self.assertEqual(published["audio"], audio_detail)
        self.assertEqual(published["scene-preview"], {"sceneEvidence": scene_preview})
        self.assertEqual(published["scene"]["sceneEvidence"], scene_detail)
        self.assertNotIn("objectTimeline", published["base"])
        self.assertEqual([clip["label"] for clip in published["scene"]["objectTimeline"]], ["cup"])
        self.assertEqual(published["scene"]["objectTimeline"], final["objectTimeline"])
        self.assertEqual(final["segments"], published["base"]["segments"])
        self.assertEqual(final["audioLayers"], audio_detail["audioLayers"])
        for worker in (ffmpeg, recognize, audio, video):
            worker.assert_called_once()

    def test_scene_geometry_precedes_recognition_and_keeps_native_sampling(self):
        """Expose an independent raw scene early and enrich only the final result."""
        clock = [(index, 40 * index) for index in range(40)]
        box = [.46, .25, .07, .06]
        regions = [{"box": box, "changedPixels": 200}]
        candidates = [{"sourceFrame": index, "startMs": 40 * index, "endMs": 40 * (index + 1),
                       "regions": deepcopy(regions)} for index in (16, 20)]
        changes = {"status": "ok", "mode": "measure", "rows": candidates}
        reading = {"regions": [{"sourceFrame": 16, "index": 0, "status": "recognized",
                                "text": [{"text": "Menu", "box": box}]}]}
        received = []

        def decode(_inputs, _folder, plan, **_kwargs):
            self.assertEqual(len(received), 1)
            self.assertEqual(received[0]["shotStartsMs"], [800])
            self.assertEqual([row["sourceFrame"] for row in received[0]["frameChanges"]["rows"]], [16])
            baseline = video_scene.sample_plan(clock, {20}, "basic")
            self.assertEqual([(row["sourceFrame"], row["ocr"], row["objects"]) for row in baseline],
                             [(row["sourceFrame"], row["ocr"], row["objects"]) for row in plan])

        with patch.object(video_scene, "probe_video", return_value=True), \
                patch.object(video_scene, "scan_scene", return_value=(clock, {20}, changes)), \
                patch.object(video_scene, "decode_samples", side_effect=decode) as decode_frames, \
                patch.object(video_scene, "run_worker", return_value={"status": "ok", "frameChangeRecognition": reading}):
            result = video_scene.review_scene.__wrapped__("media.mp4", None, "mov", object_sampling="basic",
                                                         publish_preview=received.append)

        decode_frames.assert_called_once()
        self.assertEqual(result["status"], "ok")
        preview = received[0]
        self.assertEqual(preview["status"], "partial")
        self.assertNotIn("frames", preview)
        self.assertNotIn("recognition", preview["frameChanges"]["rows"][0]["regions"][0])
        self.assertEqual(result["frameChanges"]["rows"][0]["regions"][0]["recognition"]["text"][0]["text"], "Menu")

    def test_early_scan_keeps_final_face_regions_and_shot_cuts(self):
        """Recognize a prepared scene once, with the same complete visual inputs."""
        clock = [(index, 40 * index) for index in range(40)]
        box = [.1, .2, .3, .4]
        evidence = {"timeline": {"stepMs": 40, "frames": [[[1, *box]]] * len(clock)},
                    "editorTimeline": {"shots": [{"startMs": 800}]}}
        scan = clock, {20}, None

        with patch.object(video_scene, "probe_video", return_value=True), \
                patch.object(video_scene, "scan_scene", side_effect=AssertionError("duplicate scan")), \
                patch.object(video_scene, "decode_samples") as decode, \
                patch.object(video_scene, "run_worker", return_value={"status": "ok"}):
            result = video_scene.review_scene.__wrapped__(
                "media.mp4", None, "mov", evidence, prepared_scan=lambda: (scan, 345))

        self.assertEqual(result["shotStartsMs"], [800])
        self.assertEqual(result["earlyScanMs"], 345)
        self.assertTrue(decode.call_args.args[2])
        self.assertTrue(all(sample["faces"] == [box] for sample in decode.call_args.args[2]))

    def test_early_scan_abandons_timer_when_faces_finish_quickly(self):
        """A short face pass enters the normal scene immediately with no extra scan."""
        with patch.object(video_scene, "scan_scene") as scan:
            with video_scene.prepare_scene_during_faces("media.mp4", "mov", 10) as (finish, result):
                finish()
                self.assertIsNone(result())
        scan.assert_not_called()

    def test_face_gate_starts_early_scan_once_and_scene_consumes_it(self):
        """Wait for the active face stage and skip warming a cached scene."""
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "media.mp4"
            source.write_bytes(b"video")
            checkpoint = AnalysisRevolver(root / "cache")
            early = Mock(return_value=(([], set(), None), 10))
            finish = Mock()
            open_scan = Mock(side_effect=lambda *args: nullcontext((finish, early)))

            def faces(_source, _wav, _offset, report, *, emit, **options):
                emit({"stage": "light-asd", "state": "queued"})
                open_scan.assert_not_called()
                emit({"stage": "light-asd", "state": "running"})
                emit({"stage": "light-asd", "state": "running", "chunk": 2})
                report["videoEvidence"] = {"stages": {"light-asd": "ok", "yunet": "ok"}, "phrases": {}}

            def scene(*args, prepared_scan, **options):
                finish.assert_called_once()
                self.assertIs(prepared_scan, early)
                prepared_scan()
                return {"status": "ok", "frames": []}

            speech = {"segments": [], "text": "", "srt": "", "durationMs": 1000, "language": "en"}
            with patch.dict("os.environ", {"VOICE_SCENE_SCAN_DELAY": "7", "VOICE_VIDEO_PARALLEL": "1"}), \
                    patch.object(media_transcript, "pilot_resources", return_value=None), \
                    patch.object(media_transcript, "host_threads", return_value=8), \
                    patch.object(media_transcript, "host_memory_mib", return_value=8192), \
                    patch.object(media_transcript, "audio_offset", return_value=0), \
                    patch.object(media_transcript, "ffmpeg", side_effect=lambda args, **kw: pcm_fixture(Path(args[-1]))), \
                    patch.object(media_transcript, "transcribe_wav", return_value=speech), \
                    patch.object(media_transcript, "analyze_audio_scene", return_value={"soundAnalysisStatus": "done"}), \
                    patch.object(media_transcript, "analyze_visual_track", side_effect=faces), \
                    patch.object(media_transcript, "prepare_scene_during_faces", open_scan), \
                    patch.object(media_transcript, "review_scene", side_effect=scene):
                transcribe_media(root, "en", source, visual=True, scene=True, revolver=checkpoint)
                with patch.dict("os.environ", {"VOICE_SCENE_SCAN_DELAY": "5"}):
                    transcribe_media(root, "en", source, visual=True, scene=True, revolver=checkpoint)
            open_scan.assert_called_once_with(source, media_transcript.FORMATS, 7)
            early.assert_called_once()

    def test_fresh_scene_only_has_source_clock_and_warm_scene_skips_preview(self):
        """Publish readable previews even when speech is excluded, and reuse the full scene."""
        media = {"kind": "video", "durationMs": 1000, "streams": [
            {"kind": "audio", "index": 1, "startMs": 0}, {"kind": "video", "index": 0, "startMs": 0},
        ]}
        changes = {"status": "ok", "rows": [{"startMs": 400, "endMs": 440, "regions": []}]}

        def scene(*args, **kwargs):
            kwargs["publish_preview"]({"status": "partial", "frameChanges": changes})
            return {"status": "ok", "frames": [], "frameChanges": changes}

        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "media.mp4"
            source.write_bytes(b"scene-only fixture")
            checkpoint = AnalysisRevolver(root / "cache")

            def run():
                reports = {}
                publish = compact_graph_publisher(media, False, True,
                    lambda phase, report: reports.update({phase: deepcopy(report)}))
                final = transcribe_media(root, "en", source, selected_stages=["scene"],
                                         revolver=checkpoint, publish=publish)
                return reports, final

            with patch('voice_studio.graph.media_graph_ingest.probe_source', return_value=media), \
                    patch.object(media_transcript, "audio_offset", return_value=0), \
                    patch.object(media_transcript, "transcribe_wav") as speech, \
                    patch.object(media_transcript, "review_scene", side_effect=scene) as review:
                fresh, measured = run()
                warm, restored = run()

        speech.assert_not_called()
        review.assert_called_once()
        self.assertEqual(list(fresh), ["base", "audio", "scene-preview", "scene"])
        self.assertEqual(list(warm), ["base", "audio", "scene"])
        self.assertEqual(fresh["scene-preview"]["segments"], [])
        self.assertEqual(fresh["scene-preview"]["coverage"]["speech"][0]["status"], "pending")
        self.assertEqual(fresh["scene-preview"]["coverage"]["scene"][0]["status"], "partial")
        self.assertEqual(measured["sceneEvidence"], restored["sceneEvidence"])
        self.assertEqual(restored["analysisStages"]["scene"]["state"], "reused")

    def test_ndjson_reports_base_before_error_and_preserves_source_identity(self):
        """A late error leaves a usable early transcript on the already-flushed stream."""
        with TemporaryDirectory() as folder:
            path = Path(folder) / "media"
            path.write_bytes(b"fixture")
            handler = Mock()
            handler.wfile = BytesIO()
            handler.uploaded_media.return_value = nullcontext(path)
            handler.server = SimpleNamespace(studio=SimpleNamespace(root=path.parent))
            handler.stream_analysis.side_effect = lambda analyze: Handler.stream_analysis(handler, analyze)

            def fail_after_base(*args, publish, **kwargs):
                publish("base", {"segments": [{"text": "early"}]})
                ready = [json.loads(row) for row in handler.wfile.getvalue().splitlines()]
                self.assertEqual(ready[-1]["partial"]["phase"], "base")
                publish("audio", {"audioLayers": []})
                raise ValueError("late object recognition error")

            with patch('voice_studio.app.server.transcribe_uploaded_media', side_effect=fail_after_base):
                Handler.receive_media(handler, "en", progress=True, context=True)

        events = [json.loads(row) for row in handler.wfile.getvalue().splitlines()]
        self.assertEqual(events, [
            {"stage": "upload", "state": "done"},
            {"partial": {"phase": "base", "report": {
                "segments": [{"text": "early"}], "sourceDigest": sha256(b"fixture").hexdigest(),
            }}},
            {"partial": {"phase": "detail", "layer": "audio", "report": {"audioLayers": []}}},
            {"error": "late object recognition error"},
        ])

    def test_ndjson_delivers_final_result_after_details(self):
        """Keep the established result envelope for progressive clients."""
        handler = Mock()
        handler.wfile = BytesIO()
        report = {"segments": [{"text": "final"}], "audioLayers": []}

        def analyze(*, emit):
            emit({"partial": {"phase": "base", "report": {"segments": report["segments"]}}})
            emit({"partial": {"phase": "detail", "layer": "audio", "report": {"audioLayers": []}}})
            return report

        Handler.stream_analysis(handler, analyze)
        events = [json.loads(row) for row in handler.wfile.getvalue().splitlines()]
        self.assertEqual([event["partial"]["phase"] for event in events[1:-1]], ["base", "detail"])
        self.assertEqual(events[-1], {"result": report})

    def test_json_api_still_returns_one_final_response(self):
        """Legacy API requests do not emit progressive records."""
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "media").write_bytes(b"JSON upload source fixture")
            handler = Mock()
            handler.uploaded_media.return_value = nullcontext(root / "media")
            handler.server = SimpleNamespace(studio=SimpleNamespace(root=root))
            final = {"segments": [{"text": "final"}], "audioLayers": []}
            with patch('voice_studio.app.server.transcribe_uploaded_media', return_value=final) as analyze:
                Handler.receive_media(handler, "en")
        handler.reply.assert_called_once_with(200, final)
        handler.stream_analysis.assert_not_called()
        self.assertIsNone(analyze.call_args.kwargs["publish"])

    def test_windowed_speech_and_audio_use_the_same_contiguous_media_clock(self):
        """Long sources expose an early window and only decode audio once per window."""
        duration = SPEECH_WINDOW_MS + 3500
        metadata = {"kind": "audio", "durationMs": duration,
                    "streams": [{"kind": "audio", "index": 0, "startMs": 0, "durationMs": duration}]}
        published = []

        def publish(phase, report):
            published.append((phase, deepcopy(report)))

        def decode(source, work, start, end, stream):
            return work / "audio.wav", 0, end - start

        speech = {"segments": [{"startMs": 200, "endMs": 800, "text": "sample", "speaker": 1}]}
        layer = {"soundAnalysisStatus": "done",
                 "audioLayers": [{"kind": "music", "label": "music", "startMs": 100, "endMs": 900}]}
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "media").write_bytes(b"windowed progressive source fixture")
            with patch('voice_studio.graph.media_graph_ingest.extract_speech', side_effect=decode) as ffmpeg, \
                    patch('voice_studio.graph.media_graph_ingest.transcribe_wav', return_value=speech) as recognize, \
                    patch('voice_studio.graph.media_graph_ingest.analyze_audio_scene', return_value=layer) as audio, \
                    patch('voice_studio.graph.media_graph_ingest.window_profiles', return_value=[]):
                result = analyze_windows(root, root / "media", metadata, "en", False, False, None, publish=publish)
        self.assertEqual([phase for phase, _ in published], ["base", "audio", "base", "audio"])
        self.assertEqual([row["startMs"] for row in published[0][1]["segments"]], [200])
        self.assertEqual(published[0][1]["audioLayers"], [])
        self.assertEqual([row["startMs"] for row in published[1][1]["audioLayers"]], [100])
        self.assertEqual([row["startMs"] for row in published[2][1]["segments"]], [200, SPEECH_WINDOW_MS + 200])
        self.assertEqual([row["startMs"] for row in result["audioLayers"]], [100, SPEECH_WINDOW_MS + 100])
        self.assertEqual(published[-1][1]["audioLayers"], result["audioLayers"])
        for worker in (ffmpeg, recognize, audio):
            self.assertEqual(worker.call_count, 2)
