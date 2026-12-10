"""Exercise ordered OCR splits and the separation of graphic prep from scene OCR."""

from concurrent.futures import Future
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from voice_studio.core.media_resources import MediaResources
from voice_studio.vision import scene_ocr, video_scene


class SceneParallelismTests(TestCase):
    def test_native_batch_split_preserves_order_and_independent_failure(self):
        jobs = [(index, Path(f"crop-{index}.png")) for index in range(12)]

        def native(_args, *, input, **kwargs):
            paths = json.loads(input)
            if paths[0] == "crop-0.png":
                return "invalid"
            return json.dumps([[path] for path in paths])

        with patch.object(scene_ocr.subprocess, "check_output", side_effect=native) as invoke:
            rows = scene_ocr.vision_batches("native", jobs, 2)
        self.assertEqual(rows, [None] * 6 + [[f"crop-{index}.png"] for index in range(6, 12)])
        self.assertEqual(invoke.call_count, 2)

    def test_native_batch_workers_follow_cpu_budget_or_explicit_serial(self):
        for setting, cores, expected in ((None, 8, 2), (None, 7, 1), ("1", 14, 1), ("2", 4, 2)):
            with self.subTest(setting=setting, cores=cores):
                with (patch.object(scene_ocr.os, "getenv", return_value=setting),
                      patch.object(scene_ocr, "stage_threads", return_value=cores),
                      patch.object(scene_ocr, "vision_binary", return_value="native"),
                      patch.object(scene_ocr.shutil, "which", return_value=None),
                      patch.object(scene_ocr, "vision_batches", return_value=[[]] * 12) as batches):
                    scene_ocr.read_batches([()] * 12, page_mode=11, compile_vision=False, backend=None)
                self.assertEqual(batches.call_args.args[2], expected)

    def test_graphic_preparation_uses_bounded_resource_profile(self):
        for resources, expected in ((MediaResources(8, 8192), True),
                                    (MediaResources(7, 16384), False),
                                    (MediaResources(14, 4096), False)):
            with self.subTest(resources=resources):
                with patch("voice_studio.core.media_resources.pilot_resources", return_value=resources):
                    self.assertEqual(video_scene.graphic_preparation_parallel(), expected)

    @skipUnless(find_spec("cv2") and find_spec("numpy"), "requires vision runtime")
    def test_prepared_graphics_do_not_receive_ocr_until_ordered_merge(self):
        from voice_studio.vision import scene_graphic_ui

        with TemporaryDirectory() as directory:
            folder = Path(directory)
            request = {"samples": [], "scrollInputs": ["video"]}
            selected = {"sourceFrame": 4, "timeMs": 125, "shot": 0}

            def decode(_inputs, target, _selected, **kwargs):
                (target / "0000.png").touch()

            with (patch.object(scene_graphic_ui, "_choose_samples", return_value=[selected]),
                  patch.object(scene_graphic_ui.cv2, "imread", return_value=object()),
                  patch.object(scene_graphic_ui, "measure_graphic_ui", return_value=([], [])),
                  patch.object(scene_graphic_ui, "recognize", return_value=({}, {})) as captions,
                  patch.object(scene_graphic_ui, "read_tile_labels", return_value=({}, 0)) as tiles):
                prepared = scene_graphic_ui.prepare_scene_graphic_ui(folder, request, {}, {}, decode)
                captions.assert_not_called()
                tiles.assert_not_called()
                ready = Future()
                ready.set_result(prepared)
                report = scene_graphic_ui.measure_scene_graphic_ui(
                    folder, request, {}, {}, {}, decode, prepare=ready)
                self.assertEqual(report["status"], "ok")
                captions.assert_called_once()
                tiles.assert_called_once()
