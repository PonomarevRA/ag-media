"""Check the scene facade across scan, object, screen and primary OCR boundaries."""

from concurrent.futures import Future
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from voice_studio.core.analysis_cancel import AnalysisCancelled, CANCELLATION, analysis_cancellation
from voice_studio.vision import video_scene


class SceneWorkerContract(TestCase):
    """Exercise entry points shared by the CLI, cache and upload pipeline."""

    def test_publish_removes_private_paths_and_retains_page_indices(self):
        """
        Publish only the valid mosaic with its original index and no private filenames.
        """
        pages = [{"_mosaicFile": "../screen-scroll-0.png"}, {"_mosaicFile": "screen-scroll-8.png"}]
        publish = Mock(return_value="/preview")
        with (patch.object(video_scene, "probe_video", return_value=True),
              patch.object(video_scene, "scan_scene", return_value=([(0, 0)], [], None)),
              patch.object(video_scene, "decode_samples"),
              patch.object(video_scene, "mosaic_markdown", return_value="layout"),
              patch.object(video_scene, "run_worker", return_value={"status": "ok", "interfaceScrolls": pages})):
            report = video_scene.review_scene.__wrapped__("clip", None, "mov", publish_mosaic=publish)
        self.assertEqual(report["interfaceScrolls"], [{}, {"previewUrl": "/preview"}])
        publish.assert_called_once()
        index, path, text = publish.call_args.args
        self.assertEqual((index, path.name, text), (1, "screen-scroll-8.png", "layout"))

    @skipUnless(find_spec("cv2") and find_spec("numpy"), "requires optional vision runtime")
    def test_primary_worker_carries_cancellation_and_propagates_failure(self):
        """
        Observe the parent event on the OCR thread and unwind without returning partial success.
        """
        parent = Event()
        request = {"samples": [], "pilotFeatures": {"parallelPrimaryOcr": True}}

        def prepare(*_):
            """Check that the caller's cancellation context reached the OCR worker."""
            self.assertIs(CANCELLATION.get()[0], parent)
            raise AnalysisCancelled("cancelled")

        def wait(*_, primary, **kwargs):
            """Wait at the same join point used by the scene orchestrator."""
            return primary.result()

        with (analysis_cancellation(parent), patch("voice_studio.inference_pilot.enabled", return_value=False),
              patch.object(video_scene, "prepare_primary_ocr", side_effect=prepare),
              patch.object(video_scene, "measure_scene_frames", side_effect=wait),
              self.assertRaises(AnalysisCancelled)):
            video_scene.analyze_scene_frames(Path("."), request, None)
        self.assertFalse(parent.is_set())

    @skipUnless(find_spec("cv2") and find_spec("numpy"), "requires optional vision runtime")
    def test_missing_frame_keeps_counts_and_merges_supplemental_evidence(self):
        """
        Preserve source ordinals, panel geometry and OCR order even after a failed detector read.
        """
        import cv2
        import numpy as np

        folder = Path(self.enterContext(TemporaryDirectory()))
        samples = [dict(timeMs=i * 40, sourceFrame=i, shot=int(i >= 2), objects=True, sectors=False,
                        ocr=True, faces=[], phase=None) for i in (0, 2, 3)]
        request = dict(sampling="shots", objectSampling="basic", samples=samples)
        image = np.zeros((96, 160, 3), np.uint8)
        decoded = [(i, row, folder / f"{i}.jpg", None if i == 1 else image, 0)
                   for i, row in enumerate(samples)]
        detector = Mock(model_runs=2, cache_hits=0, compute=None)
        detector.detect.return_value = []
        box = [.2, .1, .4, .2]
        text = {"text": "flash", "box": box, "basis": "scroll-mosaic"}
        layouts = {40: [{"box": box, "elements": [text]}]}
        screens = Mock(scroll_candidates=[])
        screens.scroll.return_value = ([], {"tesseract": "ok"})
        screens.summarize.return_value = (layouts, 1, {})
        primary = Future()
        primary.set_result(({120: [{"text": "end", "box": box}]}, {"ocr": "ok"}, 1, 5))
        with (patch.object(video_scene, "is_replacement", return_value=True),
              patch("voice_studio.vision.scene_objects.ObjectDetector", return_value=detector),
              patch("voice_studio.vision.scene.adaptive.scene_samples", return_value=decoded),
              patch("voice_studio.vision.screen_analysis.ScreenAnalysis", return_value=screens),
              patch.object(video_scene, "dense_scroll_samples", return_value=[(0, 40, folder / "1.jpg", {}, 1)]),
              patch.object(video_scene, "detail_screen_states", return_value={"status": "ok"}),
              patch("voice_studio.vision.screen_states.read_screen_states", return_value=(0, {"screen-state": "failed"})),
              patch("voice_studio.vision.depth_scene.annotate_depth", return_value={}),
              patch("voice_studio.vision.scene_graphic_ui.measure_scene_graphic_ui", return_value={"status": "ok"})):
            report = video_scene.measure_scene_frames(folder, request, cv2, primary=primary)
        self.assertEqual(report["objectChecksByShot"], [
            {"shot": 0, "planned": 1, "checked": 1}, {"shot": 1, "planned": 2, "checked": 1},
        ])
        self.assertEqual(report["objectFrames"], 2)
        self.assertEqual(detector.clear_view_cache.call_count, 2)
        self.assertEqual(report["stages"], {"nanodet": "partial", "ocr": "ok"})
        self.assertEqual(report["interfaceStatus"], "partial")
        self.assertEqual(report["interfaceOcrStatuses"], {"states-screen-state": "failed", "scroll-tesseract": "ok"})
        rows = report["frames"]
        self.assertEqual([(f["sourceFrame"], f["timeMs"]) for f in rows], [(0, 0), (1, 40), (3, 120)])
        self.assertEqual(rows[1]["text"], [{"text": "flash", "box": box}])
        self.assertEqual(rows[1]["interfaces"], layouts[40])
        self.assertFalse(rows[1]["objectChecked"])
        self.assertEqual(rows[2]["text"], [{"text": "end", "box": box}])
