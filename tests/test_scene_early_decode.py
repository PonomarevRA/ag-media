"""Exercise scene decoding with one delayed face window, before any model runs."""

from contextlib import ExitStack
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from voice_studio.core.analysis_cancel import AnalysisCancelled
from voice_studio.vision import scene_overlap, video_scene
from voice_studio.vision.scene import early_decode


def window(value, cuts):
    """Give each core distinct masks and its own local cuts in milliseconds."""
    hit = [1, value, .2, .3, .4, 0, 1]
    return {"timeline": {"frames": [[hit] for _ in range(12)]},
            "editorTimeline": {"shots": [{"startMs": t} for t in cuts]}}


class EarlyDecodeTests(unittest.TestCase):
    """Guard exact reuse, ordinary fallback and request cancellation."""

    def setUp(self):
        """Arrange two overlapping cores and hold the second until prepared_view joins."""
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(TemporaryDirectory()))
        self.video = self.root / "clip.avi"
        self.video.write_bytes(b"source")
        self.scan = ([(i, i * 40) for i in range(20)], [], None)
        self.masks = {0: window(.1, [0])}
        self.tail = window(.7, [0])
        self.calls = []
        self.state = dict(plan=[(0, 400, 0, 480), (400, 800, 320, 800)],
                          workers=[SimpleNamespace(scene_masks=self.masks)],
                          cancel=Event(), tasks=[SimpleNamespace(result=self.release)])
        stack.enter_context(patch.dict(os.environ, AG_DAG_EARLY="1", AG_DAG_DELTA="0"))
        stack.enter_context(patch.object(video_scene, "probe_video", return_value=True))
        stack.enter_context(patch("voice_studio.vision.video_revolver.preload_gpu"))
        stack.enter_context(patch.object(video_scene, "scene_pilot_features", return_value={}))
        stack.enter_context(patch.object(video_scene, "scene_ocr_pilot", return_value=None))
        self.worker = stack.enter_context(patch.object(video_scene, "run_worker", side_effect=self.inspect))
        self.real_decode = video_scene.decode_samples
        self.decode = stack.enter_context(patch.object(video_scene, "decode_samples", side_effect=self.stage))
        self.events = stack.enter_context(patch.object(early_decode, "event"))
        self.span = stack.enter_context(patch.object(early_decode.runtime_policy, "span"))

    def release(self):
        """Publish the last face window only when the ordinary join is reached."""
        self.calls.append("join")
        if self.tail is not None:
            self.masks[320] = self.tail

    def stage(self, inputs, folder, plan, **options):
        """Write identifiable stand-ins for each decoded native frame."""
        self.calls.append("decode")
        if folder.name == "delta":
            self.assertTrue(all("faces" not in row for row in plan))
        for i, sample in enumerate(plan):
            (folder / f"{i:04}.jpg").write_bytes(bytes([sample["sourceFrame"]]))

    def inspect(self, module, args, *unused, **options):
        """Read exactly the JPEGs and JSON presented to the worker boundary."""
        self.calls.append("worker")
        root = args[0]
        self.samples = json.loads((root / "samples.json").read_text())["samples"]
        self.pixels = [(root / f"{i:04}.jpg").read_bytes() for i in range(len(self.samples))]
        return {"status": "ok"}

    def run_lane(self):
        """Pass a fixed native clock to the real scene planner under the request scope."""
        self.job = scene_overlap.EarlyScene("avi", self.root, Event())
        return self.job.run(self.video, "basic", self.state, lambda: (self.scan, 3), False, False, None)

    def test_masks_after_decode(self):
        """Require exactly one early batch and use the later core's final masks."""
        self.assertEqual(self.run_lane()["status"], "ok")
        self.assertEqual(self.calls, ["decode", "join", "worker"])
        self.assertFalse(self.job.samples.folder.exists())
        self.assertEqual(self.span.call_args_list[0].args[0], "early_decode")
        self.assertEqual(self.events.call_args.kwargs["ready_windows"], 1)
        for sample, pixel in zip(self.samples, self.pixels):
            self.assertEqual(pixel, bytes([sample["sourceFrame"]]))
            self.assertEqual(sample["faces"][0][0], .1 if sample["timeMs"] < 400 else .7)

    def test_new_cut(self):
        """A new late cut changes shot allocation and invalidates the staged batch."""
        self.tail = window(.7, [0, 240])
        self.assertEqual(self.run_lane()["shotStartsMs"], [560])
        self.assertEqual(self.calls, ["decode", "join", "decode", "worker"])
        self.assertEqual({r["shot"] for r in self.samples}, {0, 1})

    def test_incomplete_batch(self):
        """A missing image forces a clean batch before starting recognition."""
        self.decode.side_effect = self.partial
        self.run_lane()
        self.assertEqual(self.decode.call_count, 2)
        self.assertIsNone(self.job.samples)

    def partial(self, *args, **kwargs):
        """Skip the first decode output to simulate an unexpectedly short stream."""
        if self.decode.call_count > 1:
            self.stage(*args, **kwargs)

    def test_cancel(self):
        """Cancellation in early FFmpeg must propagate without starting another decode."""
        self.decode.side_effect = AnalysisCancelled()
        with self.assertRaises(AnalysisCancelled):
            self.run_lane()
        self.worker.assert_not_called()
        self.decode.assert_called_once()

    def test_missing_window(self):
        """Never recognize or publish a prediction when the last mask is unavailable."""
        self.tail = None
        self.assertIsNone(self.run_lane())
        self.assertFalse(self.job.samples.folder.exists())
        self.worker.assert_not_called()

    def test_same_ordinals_changed_metadata(self):
        """Require the full plan, including OCR routing, even with identical ordinals."""
        self.run_lane()
        batch = self.job.samples
        altered = [dict(row) for row in batch.plan]
        altered[0]["ocr"] = not altered[0]["ocr"]
        self.assertFalse(batch.matches(self.video, batch.inputs, batch.starts, altered))
        self.assertFalse(batch.matches(self.video, batch.inputs, [40], batch.plan))
        self.assertFalse(batch.matches(self.video, ["-i", "other"], batch.starts, batch.plan))
        self.video.write_bytes(b"replaced")
        self.assertFalse(batch.matches(self.video, batch.inputs, batch.starts, batch.plan))

    def test_disabled(self):
        """The disabled path still waits for all masks before decoding."""
        with patch.dict(os.environ, AG_DAG_EARLY="0"):
            self.run_lane()
        self.assertEqual(self.calls, ["join", "decode", "worker"])
        self.events.assert_not_called()

    def test_delta_selection(self):
        """Keep odd frames, decode only missing even ordinals and restore canonical order."""
        self.tail = window(.7, [0, 80])
        with patch.dict(os.environ, AG_DAG_DELTA="1"):
            self.assertEqual(self.run_lane()["shotStartsMs"], [400])
        self.assertEqual(self.calls, ["decode", "join", "decode", "worker"])
        delta = self.decode.call_args.args[2]
        self.assertEqual([r["sourceFrame"] for r in delta], list(range(0, 20, 2)))
        self.assertEqual(self.pixels, [bytes([i]) for i in range(20)])
        for i, row in enumerate(self.samples):
            self.assertEqual(row["shot"], i // 10)
            self.assertEqual(row["faces"][0][0], .1 if i < 10 else .7)

    def test_delta_fallback(self):
        """Hard link failure falls back into a separate clean directory."""
        self.tail = window(.7, [0, 80])
        with patch.dict(os.environ, AG_DAG_DELTA="1"), patch.object(early_decode.os, "link", side_effect=OSError):
            self.run_lane()
        self.assertEqual(self.calls, ["decode", "join", "decode", "decode", "worker"])
        self.assertEqual(self.pixels, [bytes([i]) for i in range(20)])

    def test_delta_guards(self):
        """Decline uncertain source clocks, sparse overlap and mismatched decoder options."""
        self.run_lane()
        batch = self.job.samples
        reversed_plan = list(reversed(batch.plan))
        duplicate = [batch.plan[0], *batch.plan]
        shifted = [dict(row, timeMs=row["timeMs"] + 1) for row in batch.plan]
        with patch.dict(os.environ, AG_DAG_DELTA="1"):
            for plan in (reversed_plan, duplicate, shifted):
                self.assertEqual(batch.resolve(self.video, batch.inputs, [], plan, self.root), (None, 0))
            self.assertEqual(batch.resolve(self.video, ["wrong"], [], batch.plan, self.root), (None, 0))
            self.video.write_bytes(b"changed")
            self.assertEqual(batch.resolve(self.video, batch.inputs, [], batch.plan, self.root), (None, 0))

    def test_delta_cancel(self):
        """Cancellation during the missing-frame decode cannot become a full retry."""
        self.tail = window(.7, [0, 80])
        original = self.stage

        def cancel_delta(*args, **kwargs):
            """Allow the provisional batch and cancel the second decoder."""
            if self.decode.call_count == 2:
                raise AnalysisCancelled()
            original(*args, **kwargs)

        self.decode.side_effect = cancel_delta
        with patch.dict(os.environ, AG_DAG_DELTA="1"), self.assertRaises(AnalysisCancelled):
            self.run_lane()
        self.assertEqual(self.decode.call_count, 2)
        self.worker.assert_not_called()

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg required for byte comparison")
    def test_delta_ffmpeg_bytes(self):
        """Compare a merged batch with every JPEG and sample row from a full FFmpeg pass."""
        self.tail = window(.7, [0, 80])
        with patch.dict(os.environ, AG_DAG_DELTA="1"):
            self.compare_bytes(2)

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg required for byte comparison")
    def test_ffmpeg_bytes(self):
        """Compare actual JPEG bytes and the worker sample rows on both schedules."""
        self.compare_bytes(1)

    def compare_bytes(self, expected_decodes):
        """Require expected_decodes on the candidate and exact agreement with the control."""
        video_scene.ffmpeg(["-f", "lavfi", "-i", "testsrc2=size=96x64:rate=25", "-frames:v", "20",
                            "-c:v", "ffv1", "-threads", "1", str(self.video)])
        self.decode.side_effect = self.real_decode
        self.run_lane()
        self.assertEqual(self.calls, ["join", "worker"])
        self.assertEqual(self.decode.call_count, expected_decodes)
        early = self.samples, self.pixels
        with patch.dict(os.environ, AG_DAG_EARLY="0"):
            self.run_lane()
        self.assertEqual(early, (self.samples, self.pixels))
