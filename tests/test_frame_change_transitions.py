"""Check one-way text edits, exact source timing and private priority recognition."""

from pathlib import Path
from shutil import which
from tempfile import TemporaryDirectory
from unittest import TestCase, skipIf
from unittest.mock import Mock, patch

from voice_studio.graph.frame_change_graph import change_coverage
from voice_studio.graph.media_graph_ingest import apply_scene_evidence
from voice_studio.graph.media_graph_model import build_graph
from voice_studio.vision import scene_ocr
from voice_studio.vision.frame_change_pulses import MAX_PRIORITY_REGIONS, PulseScan
from voice_studio.vision.frame_change_recognition import (
    attach_change_recognition, context_bounds, recognition_bounds, recognize_change_regions,
)
from voice_studio.vision.frame_changes import augment_plan, measure, run_scan
from voice_studio.vision.scene.clock import CLOCK_FILTER
from voice_studio.vision.scene_ocr_reuse import current_scope, scene_ocr_scope

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None


@skipIf(cv2 is None, "Requires Studio's vision runtime")
class TransitionTests(TestCase):
    """Use synthetic native frames and replace only OCR backend results."""

    def setUp(self):
        """Build a sequence of letters and a changing numeric suffix after a cut."""
        self.enterContext(patch.dict("os.environ", AC29_UNIFIED="1"))
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.frames = []
        self.images = []
        self.scan = PulseScan(100, transitions=True)
        for index, text in enumerate(("", "A", "A", "AB", "AB", "AB3", "AB3", "AB7", "AB7")):
            image = np.zeros((320, 320, 3), np.uint8)
            cv2.putText(image, text, (70, 154), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
            self.images.append(image)
            self.frames.append((100 + index, 20 * index))
            self.scan.observe(image, index)

    def make_plan(self, cuts=()):
        """Apply native then editorial cuts, returning the selected frames and report."""
        report = dict(mode="assist", status="ok", rows=[], omittedFrames=0, pulseRows=[],
                      transitionRows=list(self.scan.transition_rows(self.frames, {0})),
                      droppedPulseRegions=0, droppedTransitionRegions=0)
        plan = []
        augment_plan(plan, self.frames, set(cuts), report)
        for index, sample in enumerate(plan):
            image = self.images[sample["sourceFrame"] - 100]
            # A uniform background identifies the decoded frame in the mock OCR
            # provider even when recognition is scheduled in score order.
            marked = np.maximum(image, (index + 1) * 20)
            self.assertTrue(cv2.imwrite(str(self.folder / f"{index:04}.jpg"), marked))
        return plan, report

    def test_text_and_digit_edits_survive_exhausted_normal_ocr_and_graph_shift(self):
        """Filter stray glyphs, preserve exact times, and never debit normal OCR."""
        plan, report = self.make_plan()
        self.assertEqual([sample["sourceFrame"] for sample in plan], [101, 103, 105, 107])
        self.assertEqual((report["transitionRegions"], report["pulseRegions"]), (4, 0))
        texts = ["A", "Да", "3", "7"]
        plan[0]["changeRecognitionRegions"].append(
            dict(box=[.1, .3, .2, .2], index=1, eventRole="peak", sampleEndMs=40, transient=True)
        )
        detector = Mock(model_runs=0)
        detector.detect_region.return_value = []

        def recognize(jobs, **options):
            """Inject crop-local native results before line filtering and projection."""
            self.assertEqual(options["page_mode"], scene_ocr.ISOLATED_LINE_MODE)
            self.assertEqual(len(jobs), 4)
            batches = []
            for _, path, _, _, _ in jobs:
                index = round(np.median(cv2.imread(str(path))) / 20) - 1
                batches.append([{"text": texts[index], "box": [.35, .4, .3, .2], "score": .9},
                                {"text": "X", "box": [.2, .01, .2, .1], "score": .95},
                                {"text": "Y", "box": [.5, .4, .2, .1], "score": .1}])
            return batches, {"apple-vision": "ok"}

        with patch.object(scene_ocr, "read_batches", side_effect=recognize), scene_ocr_scope(0) as exhausted:
            result = recognize_change_regions(detector, plan, self.folder, recognize=scene_ocr.recognize)
            self.assertIs(current_scope(), exhausted)
            self.assertEqual((exhausted.dispatched, exhausted.dropped), (0, 1))
        self.assertEqual(result["priority"]["dispatched"], 4)
        self.assertEqual(detector.detect_region.call_count, 5)
        attach_change_recognition(report, result)
        scene = {"status": "ok", "frames": [], "frameChanges": report}
        self.assertEqual(change_coverage(scene)["recognition"]["priority"]["requested"], 4)
        source = {"language": "en", "sceneEvidence": {"frames": []}, "coverage": {"scene": []}}
        apply_scene_evidence(source, scene, 1000, 1300)
        graph = build_graph(source, kind="video", duration_ms=1300)
        nodes = sorted((n for n in graph["nodes"] if n["kind"] == "frame_change"), key=lambda n: n["startMs"])
        self.assertEqual([node["startMs"] for node in nodes], [1020, 1060, 1100, 1140])
        self.assertEqual([node["data"]["changeFrames"] for node in nodes], [2, 2, 2, 1])
        for node, text in zip(nodes, texts):
            data = node["data"]
            self.assertEqual(data["detectionBasis"], "short-transition")
            self.assertNotIn("returnSourceFrame", data)
            self.assertEqual(data["changeDurationMs"], 20 * data["changeFrames"])
            reading = data["recognition"]
            self.assertEqual([line["text"] for line in reading["text"]], [text])
            self.assertGreater(reading["cropBox"][2], data["box"][2])
            self.assertEqual(reading["verifiedUntilMs"], node["startMs"] + 20)

    @skipIf(which("ffmpeg") is None, "Requires Studio's FFmpeg")
    def test_native_scan_requires_both_pilot_flags(self):
        """Pass real image files through the serialized worker contract and native PTS parser."""
        for index, image in enumerate(self.images):
            self.assertTrue(cv2.imwrite(str(self.folder / f"step-{index}.png"), image))
        inputs = ["-framerate", "50", "-i", str(self.folder / "step-%d.png")]
        settings = {"pixelThreshold": 24, "mode": "assist"}

        def worker(module, arguments, imports, timeout):
            """Preserve the worker request while avoiding a separate interpreter."""
            return measure(arguments[0])

        with patch("voice_studio.vision.video_revolver.run_worker", worker):
            for unified, flash in (("0", "1"), ("1", "0"), ("1", "1")):
                with patch.dict("os.environ", AC29_UNIFIED=unified, AC20_FLASH=flash):
                    report = run_scan(inputs, self.folder, CLOCK_FILTER, settings)
                if unified == flash == "1":
                    self.assertEqual([row["startMs"] for row in report["transitionRows"]], [20, 60, 100, 140])
                else:
                    self.assertNotIn("transitionRows", report)

    def test_priority_ocr_failure_preserves_regular_result_and_detector(self):
        """Degraded priority OCR must not discard another crop or a measured object."""
        plan, _ = self.make_plan()
        region = plan[0]["changeRecognitionRegions"][0]
        plan[0]["changeRecognitionRegions"].append(
            dict(box=[.1, .3, .2, .2], index=1, eventRole="peak", sampleEndMs=40, transient=True)
        )
        detector = Mock(model_runs=0)
        detector.detect_region.side_effect = [[dict(label="cup", box=region["box"], score=.95)], []]
        regular = {1: [dict(text="Regular", box=[.1, .35, .2, .1])]}
        reader = Mock(side_effect=[RuntimeError("unavailable"), (regular, {"apple-vision": "ok"})])
        result = recognize_change_regions(detector, plan[:1], self.folder, recognize=reader)
        self.assertEqual(result["ocr"]["status"], "failed")
        self.assertEqual(result["regions"][0]["objects"][0]["label"], "cup")
        self.assertEqual(result["regions"][1]["text"], regular[1])
        self.assertEqual(reader.call_args.kwargs, {"line_limit": 6})

    def test_native_editor_and_invalid_clock_guards(self):
        """Do not carry a two-frame witness across a cut or a duplicate timestamp."""
        plan, _ = self.make_plan({3})
        self.assertEqual([row["sourceFrame"] for row in plan], [105, 107])
        rows = list(self.scan.transition_rows(self.frames, {3}))
        self.assertEqual(rows[0]["regions"][0]["changeFrames"], 1)
        self.frames[2] = (102, 20)
        self.assertNotIn(101, [row["sourceFrame"] for row in self.scan.transition_rows(self.frames, {})])

    def test_pulse_context_enabled_only_for_unified_mode(self):
        """Keep AC20 crops unchanged and allow the enlarged OCR crop to reach frame edges."""
        plan, _ = self.make_plan()
        region = plan[0]["changeRecognitionRegions"][0]
        region.pop("changeScore")
        region.update(pulseScore=.95, box=[.02, .8, .1, .15])
        left, _, _, bottom = context_bounds(region, 320, 320)
        self.assertEqual((left, bottom), (0, 320))
        expected = recognition_bounds(region["box"], 320, 320)
        with patch.dict("os.environ", AC29_UNIFIED="0"):
            reader = Mock(return_value=({}, {}))
            result = recognize_change_regions(None, plan[:1], self.folder, recognize=reader)
        self.assertNotIn("priority", result)
        self.assertEqual(reader.call_args.kwargs, {"line_limit": 6})
        self.assertEqual(reader.call_args.args[0][0][3:], (expected[2]-expected[0], expected[3]-expected[1]))

    def test_oversized_requests_bound_detector_and_ocr_together(self):
        """Defend the worker's own cap independently of the sampling plan."""
        plan, _ = self.make_plan()
        region = plan[0]["changeRecognitionRegions"][0]
        plan[0]["changeRecognitionRegions"] = [dict(region, index=i) for i in range(MAX_PRIORITY_REGIONS + 4)]
        detector = Mock(model_runs=0)
        detector.detect_region.return_value = []
        reader = Mock(return_value=({}, {}))
        result = recognize_change_regions(detector, plan[:1], self.folder, recognize=reader)
        self.assertEqual(detector.detect_region.call_count, MAX_PRIORITY_REGIONS)
        self.assertEqual(len(reader.call_args.args[0]), MAX_PRIORITY_REGIONS)
        self.assertEqual(result["candidatesChecked"], MAX_PRIORITY_REGIONS + 4)
