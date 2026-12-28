"""Check replay through the production window and upload paths with synthetic workers."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import wave

from voice_studio.graph import media_graph_ingest as ingest
from voice_studio.graph.media_analysis_revolver import AnalysisRevolver
from voice_studio.graph.media_stage_cache import IncrementalStages, usable_visual
from voice_studio.graph.media_stage_selection import StageSelection
from voice_studio.speech import media_transcript
from voice_studio.speech.gigaam import GIGAAM_ID, GIGAAM_MODEL
from voice_studio.vision import video_revolver as video


def activity_report(gap):
    """Keep one expression sample so a failed core still leaves useful evidence."""
    windows = []
    for start in (0, 5000, 10000):
        failed = gap and start == 5000
        windows.append({"startMs": start, "endMs": start + 5000,
                        "coveredEndMs": start if failed else start + 5000,
                        "status": "failed" if failed else "ok"})
    return {"activityCoverage": {"durationMs": 15000, "windows": windows},
            "facialExpressions": {"status": "ok", "samples": [
                {"timeMs": 0, "track": 1, "faceId": 1, "label": "neutral", "confidence": .9, "status": "ok"}]},
            "timeline": {"stepMs": 40, "frames": [[[1, .1, .1, .3, .3, 0, 1]]] + [[]] * 374}}


class WindowCacheTests(TestCase):
    def setUp(self):
        """Isolate checkpoints and all worker output in a disposable directory."""
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.source = self.root / "source"
        self.source.write_bytes(b"window fixture")
        self.enterContext(patch.object(ingest, "temporary_directory", side_effect=TemporaryDirectory))
        self.enterContext(patch.object(ingest, "visual_clip"))
        self.enterContext(patch.object(ingest, "scan_shots", return_value=[]))

    def run_video(self, directory, selected):
        """Use a fresh cache reader on every run, including cache-only requests."""
        events = []
        metadata = {"kind": "video", "durationMs": 15000, "streams": []}
        cache = AnalysisRevolver(directory)
        report = ingest.analyze_windows(self.root, self.source, metadata, "en", True, False, None,
                                        speakers=False, revolver=cache, emit=events.append,
                                        selection=StageSelection(selected))
        return report, events, cache.counts.get("layers", {}).get("visual", {})

    def test_silent_video_gap_is_visible_and_retried_in_both_modes(self):
        """Exercise real expression aggregation and progress for a video without audio."""
        self.enterContext(patch.object(video, "ASD_WEIGHTS", Path(__file__)))
        self.enterContext(patch.object(video, "LEGACY_PYTHON", Path(__file__)))

        def review(source, wav, phrases, offset, formats, **options):
            """Bypass model discovery and feed the normal collector its measured windows."""
            return video.collect_evidence(source, wav, phrases, offset, formats, {"stages": {}},
                                          options["emit"], duration_ms=options["duration_ms"])

        self.enterContext(patch.object(media_transcript, "review_video", side_effect=review))
        for directory, selected in (("ordinary", None), ("selected", ["visual"])):
            with self.subTest(mode=directory), patch.object(video, "score_visible_faces", side_effect=[
                    ({}, activity_report(True)), ({}, activity_report(False))]) as score:
                path = self.root / directory
                first, events, stats = self.run_video(path, selected)
                gap = first["coverage"]["face"][1]
                self.assertEqual((gap["startMs"], gap["endMs"], gap["status"]), (5000, 10000, "failed"))
                self.assertEqual(len(first["videoEvidence"]["facialExpressions"]["samples"]), 1)
                self.assertFalse(stats["reused"])
                self.assertFalse(list(path.rglob("face-reid-windowed-1.json.gz")))
                self.assertFalse(list((path / "0" / "visual").rglob("complete.json.gz")))
                self.assertFalse(any(event.get("reused") or event.get("state") == "done"
                                     for event in events if event.get("stage") in ("light-asd", "yunet")))
                self.assertIn("partial", [event["state"] for event in events if event.get("stage") == "light-asd"])
                if selected:
                    self.assertEqual(first["analysisStages"]["visual"]["state"], "failed")
                retry, _, stats = self.run_video(path, selected)
                self.assertEqual(retry["coverage"]["face"][1]["status"], "sampled")
                self.assertFalse(stats["reused"])
                restored, events, stats = self.run_video(path, [])
                self.assertEqual(restored["analysisStages"]["visual"]["state"], "reused")
                self.assertTrue(stats["reused"])
                self.assertIn("skipped", [event["state"] for event in events if event.get("stage") == "light-asd"])
                self.assertEqual(score.call_count, 2)

    def test_old_checkpoints_cannot_hide_failed_windows(self):
        """Seed both old formats with correct digests but incomplete measurements."""
        path = self.root / "legacy"
        window = AnalysisRevolver(path).child("0")
        speech = {"local": {"segments": []}, "offset": 0, "audioMs": 0, "status": "empty"}
        old = {"evidence": {**activity_report(True), "stages": {"light-asd": "no-phrases", "yunet": "ok"}},
               "segments": []}
        internal = window.child_for_input("vision", {"revision": "legacy", "speech": speech, "peopleCount": None})
        internal.save("face-reid-windowed-1", old)
        cache = IncrementalStages(window, "legacy")
        cache.run("visual", {"peopleCount": None}, [], lambda: old, bool)
        with patch.object(ingest, "collect_faces", return_value={
                **activity_report(False), "stages": {"light-asd": "no-phrases", "yunet": "ok"}}) as faces:
            passive, events, _ = self.run_video(path, [])
            self.assertEqual(passive["analysisStages"]["visual"]["state"], "invalidated")
            self.assertFalse(any(row.get("cacheHit") for row in events if row.get("cacheLayer") == "visual"))
            faces.assert_not_called()
            result, _, stats = self.run_video(path, None)
            self.assertEqual(result["coverage"]["face"][1]["status"], "sampled")
            self.assertFalse(stats["reused"])
            faces.assert_called_once()
            self.run_video(path, None)
            faces.assert_called_once()

    def test_ordinary_gap_does_not_claim_an_earlier_selective_hit(self):
        """A second reader may hold a good checkpoint while the active worker just failed."""
        path = self.root / "mixed"
        stages = {"light-asd": "no-phrases", "yunet": "ok"}
        with patch.object(ingest, "collect_faces", side_effect=[
                {**activity_report(False), "stages": stages}, {**activity_report(True), "stages": stages}]):
            self.run_video(path, ["visual"])
            result, _, stats = self.run_video(path, None)
            self.assertEqual(result["coverage"]["face"][1]["status"], "failed")
            self.assertFalse(stats["reused"])

    def test_only_terminal_no_video_shorter_than_one_frame_is_reusable(self):
        """Validate time bounds even when an earlier worker skipped active speech."""
        for status in ("no-phrases", "partial", "ok"):
            evidence = activity_report(False)
            evidence["stages"] = {"light-asd": status, "yunet": "ok"}
            coverage = evidence["activityCoverage"]
            tail = coverage["windows"][-1]
            report = {"videoEvidence": evidence}
            tail.update(status="no-video", coveredEndMs=10000)
            for length, valid in ((0, False), (39, True), (40, False)):
                tail["endMs"] = coverage["durationMs"] = 10000 + length
                self.assertEqual(usable_visual(report), valid, (status, length))
            tail.update(status="ok", endMs=15000, coveredEndMs=14960)
            coverage["durationMs"] = 15000
            self.assertFalse(usable_visual(report))
            tail["coveredEndMs"] = 15000
            coverage["windows"].pop(1)
            self.assertFalse(usable_visual(report))

    def test_retry_only_partial_speech_then_reuse_unresolved_and_silence(self):
        """Preserve marked uncertainty in the second window across a first-window retry."""
        metadata = {"kind": "audio", "durationMs": 122000,
                    "streams": [{"kind": "audio", "index": 0, "startMs": 0}]}
        attempts = []

        def recognize(wav, *args, **kwargs):
            """Return two usable cues, then successfully measure silence during retry."""
            attempts.append(int(wav.name))
            if len(attempts) == 3:
                raise ValueError(ingest.NO_SPEECH)
            state = "partial" if len(attempts) == 1 else "done"
            return {"segments": [{"startMs": 0, "endMs": 200, "text": "word"}],
                    "recognitionRecovery": {"status": state, "unresolved": [{"startMs": 0, "endMs": 200}]}}

        def extract(source, work, start, end, audio):
            """Carry the window's clock through the synthetic WAV filename."""
            return work / str(start), 0, end - start

        def run():
            """Exercise speech selection without invoking the unrelated audio classifier."""
            return ingest.analyze_windows(self.root, self.source, metadata, "en", False, False, None,
                                          speakers=False, selection=StageSelection(["speech"]),
                                          revolver=AnalysisRevolver(self.root / "speech"))

        with patch.object(ingest, "extract_speech", side_effect=extract), \
                patch.object(ingest, "transcribe_wav", side_effect=recognize):
            first = run()
            second = run()
            self.assertEqual(attempts, [0, 120000, 0])
            self.assertEqual(first["analysisStages"]["speech"]["state"], "failed")
            self.assertEqual(len(first["segments"]), 2)
            self.assertEqual(second["coverage"]["speech"][0]["status"], "empty")
            self.assertEqual(second["coverage"]["speech"][1]["status"], "unresolved")
            self.assertEqual(run()["analysisStages"]["speech"]["state"], "reused")
            self.assertEqual(len(attempts), 3)

    def test_old_failed_speech_is_replaced_by_a_reusable_language_decision(self):
        """A valid digest cannot turn an old retryable fallback into a permanent transcript."""
        path = self.root / "windows"
        metadata = {"kind": "audio", "durationMs": 1000, "streams": [{"kind": "audio", "startMs": 0}]}
        settings = {"language": "ru", "speakers": False, "speakerCount": None,
                    "quality": True, "mergeSimilar": False, "emptyRussianFallback": 1}
        old = {"offset": 0, "audioMs": 1000, "status": "ok", "local": {
            "segments": [], "recognitionFallback": {"reason": "recognition-failed"}}}
        cache = IncrementalStages(AnalysisRevolver(path).child("0"), "legacy")
        cache.run("speech", settings, None, lambda: old, bool)
        decision = {"language": "en", "segments": [{"startMs": 0, "endMs": 200, "text": "word"}],
                    "recognitionFallback": {"reason": "language-mismatch"},
                    "recognitionRecovery": {"status": "done", "unresolved": []}}
        with patch.object(ingest, "extract_speech", return_value=(self.source, 0, 1000)), \
                patch.object(ingest, "transcribe_wav", return_value=decision) as recognize:
            for state in ("done", "reused"):
                events = []
                result = ingest.analyze_windows(self.root, self.source, metadata, "ru", False, False, None,
                                                selection=StageSelection(["speech"]), speakers=False,
                                                emit=events.append, revolver=AnalysisRevolver(path))
                self.assertEqual(result["analysisStages"]["speech"]["state"], state)
                self.assertEqual(result["language"], "en")
                self.assertEqual(result["recognitionFallback"]["reason"], "language-mismatch")
            recognize.assert_called_once()
            self.assertIn({"durationMs": 1000}, events)
            self.assertIn("whisper-recovery", [row["stage"] for row in events if row.get("reused")])

    def test_gigaam_fault_returns_whisper_then_retries_provider(self):
        """Route through the upload pipeline twice and then replay only the healthy result."""
        def decode(arguments, **options):
            """Produce one second of canonical PCM without invoking an external decoder."""
            with wave.open(str(arguments[-1]), "wb") as stream:
                stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                stream.writeframes(b"\x00\x00" * 16000)

        def run():
            """Use the same upload settings and checkpoint directory after restart."""
            return media_transcript.transcribe_media(
                self.root, "ru", self.source, clip_languages=True, selected_stages=["speech"],
                revolver=AnalysisRevolver(self.root / "upload"))

        raw = [{"text": "Тест", "offsets": {"from": 0, "to": 500}}]
        self.enterContext(patch.object(media_transcript, "temporary_directory", side_effect=TemporaryDirectory))
        self.enterContext(patch.object(media_transcript, "ffmpeg", side_effect=decode))
        self.enterContext(patch.object(media_transcript, "audio_offset", return_value=0))
        self.enterContext(patch.object(media_transcript, "probe_source", return_value={"durationMs": 1000}))
        self.enterContext(patch.object(media_transcript, "is_replacement", return_value=False))
        self.enterContext(patch.object(media_transcript, "russian_provider", return_value=GIGAAM_ID))
        self.enterContext(patch("voice_studio.graph.media_stage_cache.analysis_fingerprint", return_value="rev"))
        snapshot = self.enterContext(patch.object(media_transcript, "current_snapshot")).return_value
        snapshot.invoke_mod.side_effect = [OSError("temporary fault"), [{"transcription": raw}]]
        whisper = self.enterContext(patch.object(media_transcript, "recognize_file", return_value=raw))
        first = run()
        self.assertEqual(first["recognitionFallback"]["reason"], "recognition-failed")
        self.assertEqual(first["analysisStages"]["speech"]["state"], "failed")
        self.assertEqual(first["segments"][0]["text"], "Тест")
        self.assertEqual(run()["recognitionModel"], GIGAAM_MODEL)
        self.assertEqual(run()["analysisStages"]["speech"]["state"], "reused")
        self.assertEqual(snapshot.invoke_mod.call_count, 2)
        whisper.assert_called_once()

        # An empty fallback must not erase the fault and become measured silence.
        snapshot.invoke_mod.side_effect = [OSError("temporary fault"), [{"transcription": raw}]]
        whisper.return_value = []
        metadata = {"kind": "audio", "durationMs": 1000, "streams": [{"kind": "audio", "startMs": 0}]}
        wav = self.root / "pcm.wav"
        decode([wav])
        with patch.object(ingest, "extract_speech", return_value=(wav, 0, 1000)):
            for expected in ("failed", "done", "reused"):
                result = ingest.analyze_windows(self.root, self.source, metadata, "ru", False, False, None,
                                                quality=False, speakers=False, selection=StageSelection(["speech"]),
                                                revolver=AnalysisRevolver(self.root / "empty-fallback"))
                self.assertEqual(result["analysisStages"]["speech"]["state"], expected)
            self.assertEqual(result["segments"][0]["text"], "Тест")
        self.assertEqual(snapshot.invoke_mod.call_count, 4)
