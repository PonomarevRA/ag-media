"""Regression checks for the private streaming pilot and its resource decisions."""
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
import os
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from voice_studio import model_manager, stream_resources, stream_tuning
from voice_studio.vision.scene.concurrent_passes import apply_depth, start_depth
from voice_studio.vision.scene.streaming import ScreenLane


class Learning(unittest.TestCase):
    """Simulate complete uploads while keeping private history out of the user's profile."""

    def setUp(self):
        """Establish a deterministic sampler and an empty profile."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name)
        self.enterContext(patch.object(stream_tuning.pilot, "home", return_value=self.home))
        self.enterContext(patch.object(stream_tuning, "tree_mib", return_value=3210))
        self.report = {"sceneEvidence": {"status": "ok", "frames": [{"timeMs": 10}],
                                         "stages": {"apple-vision": "ok"}}}
        self.run = SimpleNamespace(cached=False, partial=False, rejected=set(), applied={"scene"})

    def measure(self, wall, report=None, *, scope="stable", applied=True):
        """Run a complete observation with controlled resource use and optional missing work."""
        trial = stream_tuning.StreamTrial(scope, ["base", "both"], 4608)
        trial.close()
        self.assertFalse(trial.thread.is_alive())
        trial.peak = 3210
        if applied and trial.option == "both":
            trial.applied.update(("earlyObjects", "earlyUi"))
        trial.finish(self.run, wall, report if report is not None else self.report)
        return trial

    def test_learning(self):
        """Learn from real elapsed time within one scope and reject an altered frame."""
        self.assertEqual(["base", "both", "base", "both", "both"],
                         [self.measure(ms).option for ms in (110, 80, 115, 88, 82)])
        self.assertEqual("base", self.measure(87, scope="changed").option)
        self.report["sceneEvidence"]["frames"][0]["timeMs"] = 11
        self.assertEqual("both", self.measure(72).option)
        self.assertEqual("base", self.measure(80).option)

    def test_incomplete(self):
        """No history is learned from an unhealthy OCR worker, cache or partial result."""
        for attr in ("partial", "cached"):
            setattr(self.run, attr, True)
            self.assertFalse(self.measure(30).path.exists())
            setattr(self.run, attr, False)
        self.report["sceneEvidence"]["stages"]["apple-vision"] = "partial"
        self.assertFalse(self.measure(50).path.exists())
        self.report["sceneEvidence"]["stages"]["apple-vision"] = "ok"
        self.measure(80)
        self.measure(60, applied=False)
        self.assertEqual("both", self.measure(70).option)

    def test_torn_file(self):
        """Corrupt calibration files and invalid row types cannot bypass the baseline."""
        path = self.home / "file"
        path.write_text("{")
        self.assertEqual({}, stream_tuning.read_rows(path))
        self.assertFalse(stream_tuning.valid({"stamp": "yesterday"}))


class Coordination(unittest.TestCase):
    """Cover worker lifetime, the ordered UI lane and depth revalidation."""

    def test_retire_idle_only(self):
        """Close idle sessions once, even if a nested close arrives."""
        manager = model_manager.ModelManager()
        close = Mock()
        manager.entries["model"] = model_manager.Entry(100, close, users=1)
        self.assertFalse(manager.retire_idle("model"))
        manager.entries["model"].users = 0
        self.assertTrue(manager.retire_idle("model"))
        self.assertFalse(manager.retire_idle("model"))
        close.assert_called_once()

    def test_reuse_lanes(self):
        """Never override a configured single lane or a different plan."""
        state = dict(plan=[1], workers=[1, 2, 3], command="a", scene_requested=True)
        with patch.object(stream_resources, "target_mib", return_value=4608):
            self.assertEqual(2, stream_resources.scoring_lanes(3, state, [1], "a"))
            self.assertEqual(3, stream_resources.scoring_lanes(3, state, [1], "b"))
            with patch.dict(os.environ, {"AG_MEDIA_ACTIVITY_LANES": "1"}):
                self.assertEqual(1, stream_resources.scoring_lanes(3, state, [1], "a"))

    def test_ordered_ui(self):
        """Preserve sample order and drain references before layouts are built."""
        activity, screens = Mock(), Mock()
        with ThreadPoolExecutor(1) as worker:
            lane = ScreenLane(worker)
            for i in range(5):
                lane.submit(activity, screens, i, None, {"ocr": i % 2, "changeOnly": i == 0}, [])
                self.assertLessEqual(len(lane.pending), 2)
            lane.finish()
            self.assertFalse(lane.pending)
        self.assertEqual([1, 3], [c.args[0] for c in screens.sample.call_args_list])
        self.assertEqual([1, 2, 3, 4], [c.args[0] for c in activity.add.call_args_list])

    def test_depth(self):
        """Invalidated input must fall back even if a new frame has only faces."""
        frames = [{"sourceFrame": 3, "objects": [{"label": "person", "box": [1, 2, 3, 4]}]}]
        with patch("voice_studio.vision.depth_scene.annotate_depth", return_value="ok") as depth:
            with ThreadPoolExecutor(1) as worker:
                pending = start_depth(worker, frames, [], None, None)
            pending[1][0]["depthMeasured"] = True
            self.assertEqual("ok", apply_depth(pending, frames, [], None, None))
            self.assertTrue(frames[0]["depthMeasured"])
            self.assertEqual(1, depth.call_count)
            frames.append({"sourceFrame": 4, "objects": []})
            apply_depth(pending, frames, [], None, None)
            self.assertEqual(2, depth.call_count)

    def test_ordered_read_ahead(self):
        """Keep seek order, process each stamp once and release extra readers on early close."""
        from voice_studio.vision.scene import review_decode

        class Reader:
            """One private timeline per reader, like OpenCV's capture handle."""
            def __init__(self):
                """Track cleanup and lazy seek state."""
                self.stamp = None
                self.closed = False

            def set(self, prop, value):
                """Remember the requested timestamp."""
                self.stamp = value

            def read(self):
                """Emulate one missing frame."""
                return self.stamp != 6, self.stamp

            def isOpened(self):
                """All fake readers are available at creation."""
                return not self.closed

            def release(self):
                """Mark a capture as released."""
                self.closed = True

        for early in (True, False):
            readers = [Reader() for _ in range(3)]
            cv = SimpleNamespace(VideoCapture=Mock(side_effect=readers[1:]), CAP_PROP_POS_MSEC=1)
            with patch.object(review_decode, "width", return_value=3):
                stream = review_decode.decode_crops("clip", readers[0], range(11), cv)
                if early:
                    self.assertEqual((0, 0), next(stream))
                    stream.close()
                else:
                    self.assertEqual([(i, i if i != 6 else None) for i in range(11)], list(stream))
            self.assertTrue(all(reader.closed for reader in readers))

    def test_error(self):
        """Worker failures must reach the caller before downstream UI consumption."""
        future = Future()
        future.set_exception(ValueError("bad input"))
        lane = ScreenLane(None)
        lane.pending.append(future)
        with self.assertRaises(ValueError):
            lane.finish()
