"""Exercise scene checkpoint selection, retries and publication with synthetic detector output."""

from copy import deepcopy
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import patch

from voice_studio.core.analysis_cancel import AnalysisCancelled, analysis_cancellation
from voice_studio.graph import media_graph_ingest as ingest
from voice_studio.graph import media_stage_cache
from voice_studio.graph.media_analysis_revolver import AnalysisRevolver, result_fingerprint
from voice_studio.graph.media_graph_model import build_graph
from voice_studio.graph.media_graph_store import MediaGraphStore, identify
from voice_studio.graph.media_stage_selection import StageSelection
from voice_studio.speech import media_transcript


def scene_report(version):
    """Return distinguishable OCR text, sample geometry and native shot boundaries."""
    text = {"text": f"Version{version}", "box": [.1, .2, .15, .1]}
    frame = {"timeMs": 0, "objects": [], "text": [text], "version": version}
    return {"status": "ok", "frames": [frame], "shotStartsMs": []}


class SceneCacheTests(TestCase):
    def setUp(self):
        """Keep media, graph snapshots and both generations of checkpoints local to each test."""
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.source = self.root / "clip.mp4"
        self.source.write_bytes(b"silent-video")
        self.path = self.root / "cache"
        self.meta = {"kind": "video", "durationMs": 15000, "hasAudio": False,
                     "streams": [{"kind": "video", "index": 0, "startMs": 0}]}
        self.enterContext(patch.dict(os.environ, {"VOICE_SCENE_OCR": "auto", "VOICE_SCENE_SCAN_DELAY": "0"}))
        self.enterContext(patch.object(ingest, "visual_clip"))
        self.enterContext(patch.object(ingest, "scan_shots", return_value=[]))
        self.faces = self.enterContext(patch.object(ingest, "collect_faces", return_value={
            "stages": {"light-asd": "no-phrases", "yunet": "ok"},
            "timeline": {"stepMs": 40, "frames": [[]]}}))
        self.detector = self.enterContext(patch.object(ingest, "review_scene", side_effect=self.detect))

    def detect(self, *args, **kwargs):
        """Mark each actual worker invocation, regardless of the requested mode."""
        return scene_report(self.detector.call_count)

    def analyze(self, selected=None, forced=None, *, visual=False, scene=True, sampling="basic"):
        """Reopen persisted state on each call, as after a process restart."""
        self.cache = AnalysisRevolver(self.path)
        self.events = []
        self.selection = StageSelection(selected, forced)
        return ingest.analyze_windows(self.root, self.source, self.meta, "en", visual, scene, None,
                                      speakers=False, emit=self.events.append, object_sampling=sampling,
                                      selection=self.selection, revolver=self.cache)

    def saved_scene(self):
        """Read the raw result by the exact key recorded by the active window."""
        layer = self.cache.counts["layers"]["scene"]
        return AnalysisRevolver(self.path / "0" / "scene" / layer["key"]).load("complete")

    def test_default_force_default_selected_and_restore_share_one_result(self):
        """The raw payload read by graph assembly must match the worker journal and disk."""
        records = []
        sequence = [(None, None), (None, ["scene"]), (None, None), (["scene"], None), ([], None)]
        with patch.object(ingest, "apply_scene_evidence", wraps=ingest.apply_scene_evidence) as apply:
            for selected, forced in sequence:
                result = self.analyze(selected, forced)
                raw = apply.call_args.args[1]
                version = result["sceneEvidence"]["frames"][0]["version"]
                layer = self.cache.counts["layers"]["scene"]
                saved = self.saved_scene()
                records.append((version, self.selection.states["scene"]["state"], layer["reused"]))
                self.assertEqual(saved["digest"], layer["resultHash"])
                self.assertEqual(result_fingerprint(raw), saved["digest"])
                self.assertEqual(saved["result"]["frames"], result["sceneEvidence"]["frames"])
                self.assertEqual(self.selection.states["scene"]["forced"], bool(forced))
        self.assertEqual(records, [(1, "done", False), (2, "done", False), (2, "reused", True),
                                   (2, "reused", True), (2, "reused", True)])
        self.assertEqual(self.detector.call_count, 2)

    def test_changed_ocr_model_and_sampling_only_invalidate_scene(self):
        """Layer keys must reflect the active provider and options without recomputing faces."""
        self.analyze(visual=True)
        with patch.dict(os.environ, {"VOICE_SCENE_OCR": "tesseract"}):
            passive = self.analyze([], visual=True, scene=False)
            self.assertEqual(passive["analysisStages"]["scene"]["state"], "invalidated")
            self.assertFalse(passive["sceneEvidence"]["frames"])
            self.assertEqual(self.detector.call_count, 1)
            changed = self.analyze(visual=True)
            self.assertEqual(changed["sceneEvidence"]["frames"][0]["version"], 2)
            self.assertTrue(self.cache.counts["layers"]["visual"]["reused"])
            self.assertTrue(self.cache.counts["layers"]["speech"]["reused"])
            original = media_stage_cache.layer_fingerprint
            with patch.object(media_stage_cache, "layer_fingerprint",
                              side_effect=lambda name: "new-model" if name == "scene" else original(name)):
                self.analyze(visual=True)
                self.analyze(visual=True, sampling="small-detail")
                self.analyze(["scene"], visual=True, sampling="small-detail")
                self.assertEqual(self.detector.call_count, 4)
                self.assertEqual(self.selection.states["scene"]["state"], "reused")
        self.assertEqual(self.faces.call_count, 1)

    def test_force_does_not_enable_disabled_inputs_from_a_previous_run(self):
        """A forced scene-only pass must use the same enabled inputs as its normal repeat."""
        self.analyze(visual=True, scene=False)
        self.analyze(visual=False)
        refined = self.analyze(forced=["scene"], visual=False)
        normal = self.analyze(visual=False)
        self.assertEqual(refined["sceneEvidence"]["frames"][0]["version"], 2)
        self.assertEqual(normal["sceneEvidence"], refined["sceneEvidence"])
        self.assertEqual(self.detector.call_count, 2)

    def test_targeted_failure_is_visible_and_retried_even_after_a_good_force_target(self):
        """A readable partial result must neither replace a good checkpoint nor suppress retry."""
        broken = scene_report(2)
        broken["ocrPilot"] = {"limit": 4, "dropped": 0}
        broken["frameChanges"] = {"status": "ok", "recognition": {"ocr": {"apple-vision": "partial"}}}
        self.detector.side_effect = [scene_report(1), broken, scene_report(3)]
        self.analyze()
        prior = self.saved_scene()
        partial = self.analyze(["scene"], ["scene"])
        self.assertEqual(partial["coverage"]["scene"][0]["reason"], "targeted-ocr")
        self.assertEqual(partial["sceneEvidence"]["frames"][0]["version"], 2)
        self.assertEqual(partial["analysisStages"]["scene"]["state"], "failed")
        self.assertEqual(self.saved_scene(), prior)
        self.assertNotIn("done", [e["state"] for e in self.events if e.get("stage") == "scene"])
        self.assertEqual(self.analyze([])["analysisStages"]["scene"]["state"], "invalidated")
        self.assertEqual(self.analyze()["sceneEvidence"]["frames"][0]["version"], 3)
        self.assertEqual(self.analyze([])["analysisStages"]["scene"]["state"], "reused")
        self.assertEqual(self.detector.call_count, 3)

    def test_cancelled_refinement_preserves_the_checkpoint_and_published_graph(self):
        """Cancel between worker return and persistence, then read the same immutable snapshot."""
        first = self.analyze()
        saved = self.saved_scene()
        store = MediaGraphStore(self.root / "graphs")
        graph = build_graph(first, kind="video", duration_ms=self.meta["durationMs"])
        snapshot = store.publish(identify(self.source), self.meta, graph, "en", {})
        cancel = Event()

        def interrupt(*args, **kwargs):
            """Simulate an accepted cancellation as the detector finishes."""
            cancel.set()
            return scene_report(2)

        self.detector.side_effect = interrupt
        with self.assertRaises(AnalysisCancelled), analysis_cancellation(cancel):
            self.analyze(["scene"], ["scene"])
        self.assertEqual(self.analyze()["sceneEvidence"]["frames"][0]["version"], 1)
        self.assertEqual(self.saved_scene(), saved)
        original = store.search(snapshot["snapshotId"], "Version1", kind="text_observation")
        self.assertEqual(original["nodes"][0]["label"], "Version1")
        self.assertEqual(self.detector.call_count, 2)

    def test_preexisting_wrong_scene_and_changed_window_inputs_do_not_leak(self):
        """Simulate an old shared checkpoint mislabeled after an OCR switch."""
        window = AnalysisRevolver(self.path).child("0")
        legacy = media_stage_cache.IncrementalStages(window, "legacy")
        legacy.run("scene", {"sampling": "basic"}, media_stage_cache.scene_inputs({}), lambda: scene_report(9), bool)
        self.assertEqual(self.analyze(["scene"])["sceneEvidence"]["frames"][0]["version"], 1)
        self.meta["durationMs"] -= 1000
        self.assertEqual(self.analyze()["sceneEvidence"]["frames"][0]["version"], 2)
        self.source.write_bytes(b"different-video")
        self.assertEqual(self.analyze()["sceneEvidence"]["frames"][0]["version"], 3)

    def test_audio_boundary_keeps_the_same_force_contract_on_each_route(self):
        """Use real short and window dispatch at and just over 120 s, replacing only workers."""
        self.meta["hasAudio"] = True
        self.meta["streams"].append({"kind": "audio", "index": 1, "startMs": 0})
        self.enterContext(patch.object(ingest, "probe_source", return_value=self.meta))
        self.enterContext(patch.object(media_transcript, "probe_source", return_value=self.meta))
        self.enterContext(patch.object(media_stage_cache, "analysis_fingerprint", return_value="fixed-revision"))
        self.enterContext(patch.object(media_transcript, "audio_offset", return_value=0))
        self.enterContext(patch.object(media_transcript, "ffmpeg",
                                     side_effect=lambda args, **opts: Path(args[-1]).write_bytes(b"pcm")))
        self.enterContext(patch.object(ingest, "extract_speech",
                                     side_effect=lambda src, work, a, b, track: (work / "pcm", 0, b - a)))
        self.enterContext(patch.object(media_transcript, "review_scene", side_effect=self.detector))
        base = {"segments": [], "durationMs": 120000, "language": "en", "srt": "", "text": ""}
        for module in (ingest, media_transcript):
            self.enterContext(patch.object(module, "transcribe_wav", side_effect=lambda *a, **k: deepcopy(base)))
            self.enterContext(patch.object(module, "analyze_audio_scene",
                                          return_value={"audioLayers": [], "soundAnalysisStatus": "done"}))
        for duration, count in ((120000, 1), (120001, 2)):
            with self.subTest(duration=duration):
                self.meta["durationMs"] = duration
                self.detector.reset_mock()
                versions = []
                for selected, forced in ((None, None), (None, ["scene"]), (None, None), (["scene"], None)):
                    result = ingest.analyze_source(
                        self.root, self.source, "video", "en", speakers=False, visual=False, scene=True,
                        selected_stages=selected, force_stages=forced, revolver=AnalysisRevolver(self.path / str(duration)))
                    versions.append([row["version"] for row in result["sceneEvidence"]["frames"]])
                expected = list(range(count + 1, 2 * count + 1))
                self.assertEqual(versions, [list(range(1, count + 1)), expected, expected, expected])
                self.assertEqual(self.detector.call_count, count * 2)
