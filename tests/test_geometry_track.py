"""Regression checks for native geometry clocks and optional upload layers."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from voice_studio.app import media_pipeline
from voice_studio.vision.geometry_track import analysis_windows, geometry_plan, report_layers, source_interface_steps
from voice_studio.vision.video_scene import decode_samples


class GeometryTrackTest(unittest.TestCase):
    def test_native_core_loads_geometry_without_optional_vision_packages(self):
        """The app process can read settings before launching the provisioned worker."""
        script = """
import sys
sys.modules.update(numpy=None, cv2=None)
from voice_studio.vision.geometry_track import perspective_mode
assert perspective_mode() in {"legacy", "projective", "tracked"}
"""
        subprocess.run([sys.executable, "-B", "-c", script],
                       cwd=Path(__file__).resolve().parents[1], check=True, timeout=20)

    def test_sampling_stays_within_each_shot_with_uneven_native_timestamps(self):
        frames = [(0, 0), (1, 141), (2, 383), (3, 510), (4, 750), (5, 920), (6, 1200)]
        rows = geometry_plan(frames, [3], 72)
        self.assertEqual([(row["sourceFrame"], row["timeMs"], row.get("previousMs")) for row in rows],
                         [(0, 0, None), (2, 383, 0), (3, 510, None), (6, 1200, 510)])

    def test_budget_keeps_both_ends_of_distributed_pairs(self):
        frames = [(i, i * 40) for i in range(450)]
        rows = geometry_plan(frames, [], 5)
        self.assertEqual(len(rows), 10)
        self.assertEqual(rows[0]["timeMs"], 0)
        for first, last in zip(rows[::2], rows[1::2]):
            self.assertEqual(last["previousMs"], first["timeMs"])
            self.assertEqual(last["timeMs"] - first["timeMs"], 480)

    def test_long_source_keeps_end_coverage_bounded(self):
        duration = 7_200_000
        windows = analysis_windows(duration)
        self.assertEqual(windows[0], (0, 8000))
        self.assertEqual(windows[-1], (duration - 8000, duration))
        self.assertEqual(sum(end - start for start, end in windows), 96_000)

    def test_ui_rhythm_preserves_contours_and_source_pixel_spacing(self):
        with TemporaryDirectory() as folder, patch("voice_studio.vision.video_scene.ffmpeg") as run:
            target = Path(folder)
            decode_samples([], target, [{"sourceFrame": 0}], lossless=True, max_side=1440)
            self.assertIn("min(1440,iw)", (target / "frames.filter").read_text())
            self.assertEqual(run.call_args.args[0][-1], str(target / "%04d.png"))
        blocks = [{"kind": "grid-cell", "box": [.1, .2, .3, .4],
                   "rhythm": {"axis": "vertical", "stepPx": 20, "support": 3}}]
        source_interface_steps(blocks, (720, 1280, 3), (2560, 2160))
        self.assertEqual(blocks[0]["rhythm"]["stepPx"], 60)
        self.assertEqual(blocks[0]["box"], [.1, .2, .3, .4])

    def test_opt_in_upload_layers_reach_final_and_progress_independently(self):
        metadata = {"kind": "video", "hasAudio": True, "durationMs": 2000}
        rows = [{"timeMs": 500, "edges": [], "vanishingPoints": [], "rhythms": []}]
        for geometry, rhythm in ((True, False), (False, True), (True, True), (False, False)):
            with self.subTest(geometry=geometry, rhythm=rhythm):
                layers = report_layers(rows, [], 23, geometry, rhythm)
                partials, progress = [], []
                with (patch.object(media_pipeline, "probe_source", return_value=metadata),
                      patch.object(media_pipeline, "transcribe_media", return_value={"segments": []}),
                      patch("voice_studio.vision.geometry_track.measure_video_geometry", return_value=layers) as measure):
                    report = media_pipeline.transcribe_uploaded_media(
                        Path("/tmp"), "auto", Path("/tmp/input.mp4"), geometry=geometry, rhythm=rhythm,
                        publish=lambda name, payload: partials.append((name, payload)), emit=progress.append,
                    )
                expected = [name for name, enabled in (("geometry", geometry), ("rhythm", rhythm)) if enabled]
                self.assertEqual([name for name, _ in partials], expected)
                self.assertEqual([event["stage"] for event in progress if event["stage"] in {"geometry", "rhythm"}
                                  and event["state"] == "done"], expected[::-1])
                self.assertEqual(report, {"segments": [], **layers})
                self.assertEqual(measure.call_count, int(geometry or rhythm))


if __name__ == "__main__":
    unittest.main()
