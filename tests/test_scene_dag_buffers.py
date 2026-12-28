"""Test actual Studio input preparation with the optional SDK and a synthetic JPEG."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

try:
    import cv2
    import numpy as np
    from ag_container import buffer_pool
except (ModuleNotFoundError, ImportError):
    cv2 = None
else:
    from voice_studio.vision import frame_pool, scene_objects, scene_ocr, scene_prefetch


@unittest.skipIf(cv2 is None, "needs vision dependencies and ag-container SDK")
class SceneBufferTests(unittest.TestCase):
    """Exercise scratch, sharing, isolation and exact fallback via the production entry points."""

    def setUp(self):
        """Use two distinct numbered JPEGs under a deterministic memory ceiling."""
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.folder / "0000.jpg"
        self.other = self.folder / "0001.jpg"
        image = np.random.default_rng(8).integers(0, 256, (108, 192, 3), dtype=np.uint8)
        self.assertTrue(cv2.imwrite(str(self.path), image))
        self.assertTrue(cv2.imwrite(str(self.other), 255 - image))
        self.enterContext(patch.dict(os.environ, AG_MEDIA_PILOT="1", AG_DAG_POOL="0", AG_DAG_SHARE="0"))
        self.enterContext(patch.object(frame_pool, "byte_limit", return_value=32 << 20))

    def test_producer_and_consumer(self):
        """Matching views share pixels across threads. A different crop or file must miss."""
        os.environ["AG_DAG_SHARE"] = "1"
        with frame_pool.scene_frame_scope(self.folder) as scene, ThreadPoolExecutor(1) as workers:
            image = frame_pool.read_frame(self.path)
            prepare = frame_pool.bind_frames(scene_objects.resize_view)
            original = workers.submit(prepare, image).result()
            self.assertIs(original, scene_objects.resize_view(image[:, :]))
            self.assertFalse(original.flags.writeable)
            for start in (0, 4):
                crop = image[:, start:start+180]
                resized = scene_objects.resize_view(crop)
                expected = cv2.resize(crop, (416, round(108 * (416 / 180))))
                np.testing.assert_array_equal(resized, expected)
            self.other.replace(self.path)
            replaced = scene_objects.resize_view(frame_pool.read_frame(self.path))
            self.assertFalse(np.array_equal(original, replaced))
            self.assertEqual(scene.dag.transforms.hits, 1)
            self.assertEqual(scene.dag.scratch.limit, 0)
            self.assertIsNot(prepare(image.copy()), original)
        self.assertEqual(scene.dag.transforms.used, 0)
        self.assertEqual(scene.dag.reserved + scene.limit, 32 << 20)

    def test_eviction_retires_source_identity(self):
        """An evicted image may outlive its key. Address reuse must not revive the key."""
        os.environ["AG_DAG_SHARE"] = "1"
        image = np.full((380, 480, 3), 40, np.uint8)
        self.assertTrue(cv2.imwrite(str(self.path), image))
        self.assertTrue(cv2.imwrite(str(self.other), 255 - image))
        with patch.object(frame_pool, "byte_limit", return_value=1 << 20):
            with frame_pool.scene_frame_scope(self.folder) as scene:
                first = frame_pool.read_frame(self.path)
                key = scene.sources[id(first)]
                gray = frame_pool.gray_frame(first, cv2)
                second = frame_pool.read_frame(self.other)
                self.assertEqual(scene.evictions, 1)
                self.assertNotIn(id(first), scene.sources)
                self.assertGreater(scene.sources[id(second)], key)
                self.assertIsNot(frame_pool.gray_frame(first, cv2), gray)
                self.assertTrue((gray == 40).all())
                self.assertTrue((frame_pool.gray_frame(second, cv2) == 215).all())
                del first
                third = frame_pool.read_frame(self.path)
                self.assertGreater(scene.sources[id(third)], key)
                self.assertEqual(len(scene.sources), 1)
                self.assertEqual(scene.dag.transforms.hits, 0)
            self.assertFalse(scene.sources)

    def test_gray_shared_across_ocr_and_graphics(self):
        """One grayscale conversion feeds both signature comparison and UI tile measurement."""
        os.environ["AG_DAG_SHARE"] = "1"
        with frame_pool.scene_frame_scope(self.folder) as scene, ThreadPoolExecutor(1) as workers:
            image = frame_pool.read_frame(self.path)
            scratch = scene_ocr.OcrSignatureScratch()
            scratch.prepare(image[:], None, cv2)
            graphics = scene_prefetch.TileCounts(workers)
            graphics.submit(self.path, image)
            self.assertIn(self.path, graphics.finish())
            expected = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (24, 24), interpolation=cv2.INTER_AREA)
            np.testing.assert_array_equal(scratch.remember(None), expected)
            self.assertEqual((scene.dag.transforms.computed, scene.dag.transforms.hits), (1, 1))

    def test_enabled_and_disabled_pool(self):
        """Compare all input floats to the original, then fail the consumer and verify release."""
        image = cv2.imread(str(self.path))
        view = scene_objects.resize_view(image)
        standard = scene_objects.DetectorInputScratch()
        reference = standard.prepare(view, 0, (416 - view.shape[0]) // 2).copy()
        detector = scene_objects.ObjectDetector.__new__(scene_objects.ObjectDetector)
        detector._input_scratch = scene_objects.DetectorInputScratch()
        detector.compute = None
        detector._infer_view = lambda data, *_: data.copy()
        with frame_pool.scene_frame_scope(self.folder) as scene:
            self.assertIsNone(scene.dag)
            np.testing.assert_array_equal(detector.detect_resized_view(view, False), reference)
        os.environ["AG_DAG_POOL"] = "1"
        detector._input_scratch = scene_objects.DetectorInputScratch()
        with frame_pool.scene_frame_scope(self.folder) as scene:
            for people in (True, False):
                np.testing.assert_array_equal(detector.detect_resized_view(view, people), reference)
                scene_ocr.OcrSignatureScratch().prepare(image, None, cv2)
            with patch.object(detector, "_infer_view", side_effect=ValueError), self.assertRaises(ValueError):
                detector.detect_resized_view(view, False)
            self.assertIsNone(detector._input_scratch._blob)
            self.assertEqual(scene.dag.scratch.reuse_by_kind, {"f": 2, "u": 1})
            self.assertEqual(scene.dag.scratch.active, 0)
            self.assertFalse(scene.dag.shared)
        self.assertEqual(scene.dag.scratch.used, 0)

    def test_sdk_unavailable(self):
        """The original code remains usable when an older SDK has no buffer module."""
        os.environ.update(AG_DAG_POOL="1", AG_DAG_SHARE="1")
        with patch.dict("sys.modules", {"ag_container.buffer_pool": None}):
            with frame_pool.scene_frame_scope(self.folder) as scene:
                self.assertIsNone(scene.dag)
                self.assertTrue(scene_objects.resize_view(frame_pool.read_frame(self.path)).flags.writeable)
