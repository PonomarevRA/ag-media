"""Check the pilot's ordering, crop isolation and overlap fallbacks."""
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from voice_studio.graph import media_object_review as review
from voice_studio.vision.scene import panel_workers, region_prefetch


class PanelOrdering(TestCase):
    """Only pure operations may run out of order. Their consumer stays ordered."""

    @patch.dict("os.environ", AG_DAG_PANEL_READS="1", AG_DAG_GEOMETRY_REUSE="1")
    def test_two_reads_and_nested_operation(self):
        """A slow first view cannot be overtaken, even inside a nested read."""
        second = Event()

        def inspect(i):
            """Use the second slot to wake up the first and verify no recursive submission."""
            self.assertFalse(panel_workers.geometry_enabled())
            if i == 0:
                self.assertTrue(second.wait(3))
            if i == 1:
                second.set()
            return next(panel_workers.ordered(abs, [(-i,)]))

        with ThreadPoolExecutor(2) as pool, panel_workers.panel_workers(pool):
            self.assertTrue(panel_workers.geometry_enabled())
            self.assertEqual(list(panel_workers.ordered(inspect, enumerate_rows(6))), list(range(6)))
        self.assertFalse(panel_workers.geometry_enabled())

    @patch.dict("os.environ", AG_DAG_PANEL_READS="1")
    def test_exception_and_cleanup(self):
        """The operation's error must reach the owner and release the borrowed pool."""
        with ThreadPoolExecutor(2) as pool, panel_workers.panel_workers(pool):
            with self.assertRaises(ValueError):
                list(panel_workers.ordered(int, [("1",), ("bad",), ("3",)]))
            self.assertEqual(list(panel_workers.ordered(int, [("4",)])), [4])

    @patch.dict("os.environ", AG_DAG_PANEL_READS="0")
    def test_off(self):
        """Without pilot admission, the original calling thread does all reads."""
        pool = Mock()
        with panel_workers.panel_workers(pool):
            self.assertEqual(list(panel_workers.ordered(abs, [(-3,)])), [3])
        pool.submit.assert_not_called()


def enumerate_rows(count):
    """Supply single-argument reads without sharing mutable objects."""
    return ((i,) for i in range(count))


@skipUnless(find_spec("cv2") and find_spec("numpy"), "vision dependencies required")
class ImageEquality(TestCase):
    """Require identical evidence and fresh work for changed inputs."""

    def test_full_summary(self):
        """Compare real OpenCV contours, crops, labels and layout order with serial execution."""
        import cv2
        import numpy as np
        from voice_studio.vision import screen_analysis as analysis
        from voice_studio.vision import screen_layout

        with TemporaryDirectory() as directory, ThreadPoolExecutor(2) as pool:
            canvas = np.full((300, 500, 3), 250, dtype=np.uint8)
            cv2.rectangle(canvas, (45, 30), (230, 84), (10, 10, 10), 3)
            paths = {}
            screens = analysis.ScreenAnalysis()
            lines = {}
            for idx in range(3):
                stamp = 500 * idx
                path = Path(directory) / f"{idx:04}.jpg"
                self.assertTrue(cv2.imwrite(str(path), canvas))
                paths[stamp] = path
                lines[stamp] = [{"text": "Test", "box": [.15, .13, .1, .05]}]
                screens.candidates.append((stamp, path, {"box": [0, 0, 1, 1], "basis": "device-crop"}))
            with patch.object(analysis, "recognize", return_value=({}, {})), \
                 patch.object(screen_layout, "_geometry", wraps=screen_layout._geometry) as geometry:
                before = screens.summarize(paths, lines)
                self.assertEqual(geometry.call_count, 6)
                geometry.reset_mock()
                with patch.dict("os.environ", AG_DAG_PANEL_READS="1", AG_DAG_GEOMETRY_REUSE="1"), \
                     panel_workers.panel_workers(pool):
                    after = screens.summarize(paths, lines)
                self.assertEqual(before, after)
                self.assertEqual(geometry.call_count, 3)

    def test_exact_inputs_and_cleanup(self):
        """Changes to threshold, people flag or a single pixel must miss the prepared crop."""
        import numpy as np
        from voice_studio.vision.scene_objects import ObjectDetector

        image = np.ones((5, 9, 3), dtype=np.uint8)
        changed = image.copy()
        changed[0, 0, 0] = 0
        detector = SimpleNamespace(prepared=[], model_runs=0, detect_resized_view=Mock(return_value=["miss"]))
        pending = Future()
        pending.set_result({region_prefetch.crop_key(image): []})
        with region_prefetch.consume(detector, pending):
            for view, people, options in ((changed, False, {}), (image, True, {}),
                                          (image, False, {"minimum_score": .4})):
                self.assertEqual(ObjectDetector._compute_primary(detector, view, people, options), ["miss"])
            self.assertEqual(ObjectDetector._compute_primary(detector, image, False, {}), [])
            self.assertEqual(ObjectDetector._compute_primary(detector, image, False, {}), ["miss"])
        self.assertEqual(detector.model_runs, 1)
        self.assertIsNone(detector.region_proposals)

    def test_failed_fork(self):
        """A declined or failed optional detector cannot suppress a normal read."""
        pending = Future()
        pending.set_exception(RuntimeError("optional network failed"))
        detector = SimpleNamespace()
        with region_prefetch.consume(detector, pending):
            self.assertEqual(detector.region_proposals, {})
        self.assertIsNone(detector.region_proposals)


class PreparedReview(TestCase):
    """Only unchanged crop inputs may consume an overlapping measurement."""

    @patch.dict("os.environ", AG_DAG_PARTIAL="1")
    @patch("voice_studio.graph.media_graph_model.object_layers", return_value={})
    def test_identity(self, layers):
        """Check both exact reuse and rejection after a box or timestamp changes."""
        original = {"frames": [{"timeMs": 10, "objects": [{"box": [1]}]}]}
        completed = review.review_input(original, True)
        measured = deepcopy(completed)
        measured["frames"][0]["objects"][0]["objectEdgeProfile"] = [8]
        early = {"sceneEvidence": measured, "objectReconciliationEvidence": {"status": "measured"}}
        cache = Mock()
        cache.revolver.counts = {"layers": {"object_review": {"reused": False, "elapsedMs": 15}}}
        for stamp, box in [(10, [1]), (11, [1]), (10, [2])]:
            scene = {"frames": [{"timeMs": stamp, "objects": [{"box": box}], "text": ["new"]}]}
            with patch.object(review, "measure_review", return_value={}) as compute:
                result = review.review_objects(Path("clip"), {"sceneEvidence": scene}, cache, emit=Mock(),
                                               prepared=(completed, early))
                row = result["sceneEvidence"]["frames"][0]
                self.assertEqual(row["text"], ["new"])
                expected = stamp == 10 and box == [1]
                self.assertEqual("objectEdgeProfile" in row["objects"][0], expected)
                self.assertEqual(compute.called, not expected)
        layers.assert_called_once()

    @patch.dict("os.environ", AG_DAG_REVIEW_OVERLAP="1", AG_DAG_PARTIAL="1", VOICE_VIDEO_PARALLEL="1")
    @patch("voice_studio.stream_resources.target_mib", return_value=4608)
    @patch("voice_studio.model_manager.MANAGER.plan")
    def test_budget(self, plan, target):
        """Preserve selective, cached and memory-constrained paths."""
        cache = SimpleNamespace(manifest={"layers": {}}, selection=SimpleNamespace(selective=False))
        plan.return_value = SimpleNamespace(overlap=True, threads=12, resident_mib=5000)
        self.assertTrue(review.can_overlap_review(cache))
        cache.selection.selective = True
        self.assertFalse(review.can_overlap_review(cache))
        cache.selection.selective = False
        cache.manifest["layers"]["object_review"] = {}
        self.assertFalse(review.can_overlap_review(cache))
        cache.manifest["layers"].clear()
        target.return_value = 3000
        self.assertFalse(review.can_overlap_review(cache))
