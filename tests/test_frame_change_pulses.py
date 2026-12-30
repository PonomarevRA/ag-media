"""Exercise the flash pilot from native pixel sampling to graph evidence."""

from io import BytesIO
from pathlib import Path
from shutil import which
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipIf
from unittest.mock import Mock, patch

from voice_studio.graph.media_graph_ingest import apply_scene_evidence
from voice_studio.graph.media_graph_model import build_graph
from voice_studio.vision.frame_change_pulses import PulseScan
from voice_studio.vision.frame_change_recognition import attach_change_recognition, recognize_change_regions
from voice_studio.vision.frame_changes import (
    MAX_FRAMES_PER_SECOND, MAX_RECOGNITION_REGIONS, SIDE, augment_plan,
    crop_witnesses, measure, run_scan, scan_pixels,
)
from voice_studio.vision.scene.change_evidence import augment_samples
from voice_studio.vision.scene.clock import CLOCK_FILTER, read_frame_clock

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None


@skipIf(cv2 is None, "Use Studio's vision worker")
class PulseTests(TestCase):
    """Use real pixel processing and deterministic recognition providers."""

    def scan(self, stamps, visible, cuts=()):
        """Read a native stream with a tiny patch below the ordinary crop threshold."""
        frames = [(100 + index, stamp) for index, stamp in enumerate(stamps)]
        payload = BytesIO()
        for index in range(len(frames)):
            image = np.zeros((SIDE, SIDE, 3), dtype=np.uint8)
            if index in visible:
                image[60:68, 48:56] = 255
            payload.write(image.tobytes())
        payload.seek(0)
        pulses = PulseScan(100)
        scan_pixels(SimpleNamespace(stdout=payload), 12, Mock(), pulses=pulses)
        report = {"mode": "assist", "status": "ok", "rows": [], "omittedFrames": 0,
                  "pulseRows": list(pulses.rows(frames, cuts)), "droppedPulseRegions": pulses.dropped}
        return frames, report

    @skipIf(which("ffmpeg") is None, "Requires the Studio FFmpeg binary")
    def test_worker_flag_and_one_frame_crop(self):
        """Use a real FFmpeg decode and clock with the worker transport in process."""
        inputs = ["-f", "lavfi", "-i", "color=black:s=320x320:r=25:d=0.32,"
                  "drawbox=x=48:y=60:w=8:h=8:color=white:t=fill:enable='eq(n,3)'"]
        settings = {"pixelThreshold": 12, "mode": "assist", "sampling": "stable-events"}

        def worker(module, arguments, imports, timeout):
            """Only replace the interpreter launcher, preserving the serialized request."""
            return measure(arguments[0])

        with TemporaryDirectory() as directory, patch("voice_studio.vision.video_revolver.run_worker", worker):
            folder = Path(directory)
            for flag in ("0", "1"):
                with patch.dict("os.environ", AC20_FLASH=flag):
                    report = run_scan(inputs, folder, CLOCK_FILTER, settings)
                frames, cuts = read_frame_clock(folder)
                plan = []
                augment_samples(plan, frames, set(cuts), set(cuts), [0], report)
                crops = [sample for sample in plan if sample.get("changeRecognitionRegions")]
                if flag == "0":
                    self.assertEqual(crops, [])
                    self.assertNotIn("pulseRegions", report)
                    continue
                sample, = crops
                region, = sample["changeRecognitionRegions"]
                self.assertEqual((sample["sourceFrame"], sample["timeMs"], region["sampleEndMs"]), (3, 120, 160))
                self.assertEqual(report["pulseRegions"], 1)

    def test_no_second_positive_frame_needed_and_no_invented_label(self):
        """A negative detector and OCR still leave exact short-return evidence."""
        frames, report = self.scan((0, 41, 81, 122), {1})
        plan = []
        augment_plan(plan, frames, set(), report)
        sample, = plan
        self.assertEqual((sample["sourceFrame"], sample["timeMs"]), (101, 41))
        detector = Mock(model_runs=0)
        detector.detect_region.return_value = []
        recognize = Mock(return_value=({}, {"status": "ok"}))
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            self.assertTrue(cv2.imwrite(str(folder / "0000.jpg"), np.zeros((SIDE, SIDE, 3), np.uint8)))
            measured = recognize_change_regions(detector, plan, folder, recognize=recognize)
        detector.detect_region.assert_called_once()
        self.assertEqual(len(recognize.call_args.args[0]), 1)
        attach_change_recognition(report, measured)
        graph_input = {"language": "en", "sceneEvidence": {"frames": []}, "coverage": {"scene": []}}
        apply_scene_evidence(graph_input, {"status": "ok", "frames": [], "frameChanges": report}, 1000, 1300)
        graph = build_graph(graph_input, kind="video", duration_ms=1300)
        node, = [node for node in graph["nodes"] if node["kind"] == "frame_change"]
        self.assertEqual((node["startMs"], node["endMs"]), (1041, 1081))
        data = node["data"]
        self.assertEqual((data["detectionBasis"], data["pulseFrames"], data["pulseDurationMs"]),
                         ("short-pulse", 1, 40))
        self.assertEqual((data["beforeSourceFrame"], data["returnSourceFrame"]), (100, 102))
        reading = data["recognition"]
        self.assertEqual((reading["status"], reading["objects"], reading["text"]), ("unclassified", [], []))
        self.assertEqual((reading["sampleTimeMs"], reading["verifiedUntilMs"]), (1041, 1081))

    def test_variable_two_frame_duration_and_cut_guards(self):
        """Require a continuous source clock through both frames and the return."""
        stamps = (0, 22, 38, 62, 88)
        frames, report = self.scan(stamps, {1, 2})
        plan = []
        augment_plan(plan, frames, set(), report)
        region, = report["rows"][0]["regions"]
        self.assertEqual((region["pulseFrames"], region["pulseDurationMs"]), (2, 40))
        self.assertEqual(plan[0]["changeRecognitionRegions"][0]["sampleEndMs"], 38)
        for cut in (1, 2, 3):
            self.assertFalse(self.scan(stamps, {1, 2}, {cut})[1]["pulseRows"])
            frames, report = self.scan(stamps, {1, 2})
            plan = []
            augment_samples(plan, frames, {cut}, set(), [0, stamps[cut]], report)
            self.assertFalse(plan)
            self.assertEqual(report["pulseRegions"], 0)
        for invalid in ((0, 20, 20, 60), (0, 20, 60, 106)):
            self.assertFalse(self.scan(invalid, {1, 2})[1]["pulseRows"])
        self.assertFalse(self.scan(stamps, {1, 2, 3})[1]["pulseRows"])
        self.assertFalse(self.scan(stamps, {4})[1]["pulseRows"])

    def test_no_motion_global_edit_or_unmatched_second_frame(self):
        """Reject a moving marker, broad exposure pulse and unrelated second box."""
        dark = np.zeros((SIDE, SIDE, 3), np.uint8)
        bright = np.full_like(dark, 255)
        patches = []
        for left in (20, 30, 40):
            image = dark.copy()
            image[40:64, left:left + 10] = 255
            patches.append(image)
        for sequence in (patches, [dark, bright, dark], [dark, patches[0], patches[2], dark]):
            scan = PulseScan(100)
            for index, image in enumerate(sequence):
                scan.observe(image, index)
            self.assertFalse(any(after - first == len(sequence) - 2 for first, after, _ in scan.pending))

    def test_priority_under_dense_clock_and_recognition_caps(self):
        """A late pulse displaces a regular row and reaches the first model job."""
        frames, report = self.scan(range(0, 480, 40), {10})
        report["rows"] = [{"sourceFrame": index, "startMs": stamp, "endMs": stamp + 40,
                           "regions": [{"box": [.6, .1, .1, .1], "changedPixels": 800}]}
                          for index, stamp in frames[:MAX_FRAMES_PER_SECOND]]
        plan = []
        augment_plan(plan, frames, set(), report)
        self.assertEqual(len(report["rows"]), MAX_FRAMES_PER_SECOND)
        self.assertEqual(report["omittedFrames"], 1)
        sample, = plan
        self.assertEqual(sample["sourceFrame"], 110)
        box = sample["changeRecognitionRegions"][0]["box"]
        regular = {"sourceFrame": 100, "shot": 0, "timeMs": 0, "changeRecognitionRegions": [
            {"transient": True, "eventRole": "onset", "sampleEndMs": 40, "box": box, "index": 0}]}
        detector = Mock(model_runs=0)
        detector.detect_region.side_effect = [[{"label": "cup", "box": box, "score": .95}], []]
        recognize = Mock(return_value=({0: [{"text": "A", "box": box}]}, {"status": "ok"}))
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            for index, shade in enumerate((0, 255)):
                image = np.full((SIDE, SIDE, 3), shade, np.uint8)
                self.assertTrue(cv2.imwrite(str(folder / f"{index:04}.jpg"), image))
            result = recognize_change_regions(detector, [regular, sample], folder, recognize=recognize)
        self.assertEqual(detector.detect_region.call_args_list[0].args[0].mean(), 255)
        reviewed, other = result["regions"]
        self.assertEqual((reviewed["sourceFrame"], other["sourceFrame"]), (110, 100))
        self.assertEqual(reviewed["objects"][0]["label"], "cup")
        self.assertEqual(reviewed["text"][0]["text"], "A")
        many = [{**report["rows"][-1], "startMs": i * 1000} for i in range(MAX_RECOGNITION_REGIONS + 10)]
        self.assertEqual(len(crop_witnesses(many, event_sampling=True)), MAX_RECOGNITION_REGIONS)
