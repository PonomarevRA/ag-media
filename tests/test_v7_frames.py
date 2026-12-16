"""Check reuse of exact BGR frames and private scope across scene workers."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import tempfile
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from voice_studio.vision import frame_pool

try:
    import cv2
    import numpy as np
except ModuleNotFoundError:
    cv2 = None
else:
    from voice_studio.vision import depth_scene, frame_batch, scene_graphic_ui


@unittest.skipIf(cv2 is None, "Requires the vision runtime")
class SceneFramesTests(unittest.TestCase):
    """Use real JPEGs and synthetic consumers to verify identity, bounds and lifetime."""

    def setUp(self):
        """Write two numbered samples and fix resource estimates for portable tests."""
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.paths = [self.folder / f"{index:04}.jpg" for index in range(2)]
        for index, path in enumerate(self.paths):
            image = np.full((80, 112, 3), (5, 88, 220 - 80 * index), np.uint8)
            self.assertTrue(cv2.imwrite(str(path), image))
        self.enterContext(patch.dict(os.environ, AG_MEDIA_PILOT="1", VOICE_MEMORY_MIB="4096",
                                     AG_MEDIA_FRAME_POOL_MIB="32"))
        self.enterContext(patch.object(frame_pool.host_limits, "memory", return_value=(8192, 4096)))

    def test_scope(self):
        """Releases and nested requests must not invalidate held arrays or leak cached pixels."""
        source = self.paths[0]
        expected = cv2.imread(str(source))
        with frame_pool.scene_frame_scope(self.folder) as pool:
            read = frame_pool.frame_reader()
            first = read(source)
            self.assertEqual(first.tobytes(), expected.tobytes())
            self.assertFalse(first.flags.writeable)
            with self.assertRaises(ValueError):
                first[0, 0] = 0
            with frame_pool.scene_frame_scope(self.folder):
                self.assertIsNot(first, frame_pool.read_frame(source))
            self.assertIs(first, frame_pool.read_frame(source))
        self.assertEqual(pool.retained, 0)
        self.assertIsNot(first, read(source))
        self.assertEqual(pool.retained, 0)
        self.assertEqual(first.tobytes(), expected.tobytes())

    def test_limits(self):
        """Evict by actual decoded bytes, not the compressed size or frame count."""
        size = cv2.imread(str(self.paths[0])).nbytes
        pool = frame_pool.SceneFrames(self.folder, size)
        first = pool.read(self.paths[0])
        pool.read(self.paths[1])
        self.assertEqual((pool.retained, pool.peak, pool.evictions), (size, size, 1))
        self.assertIsNot(first, pool.read(self.paths[0]))
        small = frame_pool.SceneFrames(self.folder, size - 1)
        self.assertEqual(small.read(self.paths[0]).tobytes(), first.tobytes())
        self.assertEqual(small.retained, 0)
        self.assertEqual(frame_pool.byte_limit(), 32 * 1024 ** 2)
        with patch.dict(os.environ, VOICE_MEMORY_MIB="1024"):
            self.assertEqual(frame_pool.byte_limit(), 16 * 1024 ** 2)
        with patch.dict(os.environ, AG_MEDIA_FRAME_POOL_MIB="0"):
            with frame_pool.scene_frame_scope(self.folder) as disabled:
                self.assertIsNone(disabled)
                self.assertTrue(frame_pool.read_frame(self.paths[0]).flags.writeable)

    def test_oversubscribed_scan(self):
        """A third sample must not invalidate every cache hit in a two-frame budget."""
        size = cv2.imread(str(self.paths[0])).nbytes
        pool = frame_pool.SceneFrames(self.folder, size * 2)
        third = self.folder / "0002.jpg"
        third.write_bytes(self.paths[0].read_bytes())
        for _ in range(2):
            for path in [*self.paths, third]:
                self.assertIsNotNone(pool.read(path))
                self.assertLessEqual(pool.retained, pool.limit)
        self.assertEqual((pool.hits, pool.misses), (1, 5))

    def test_replacement_and_failure(self):
        """A decoder miss or exception must not poison the next attempt on the same path."""
        source, other = self.paths
        with frame_pool.scene_frame_scope(self.folder) as pool:
            failed = Mock()
            failed.imread.side_effect = [OSError("invalid"), None]
            with self.assertRaises(OSError):
                pool.read(source, failed)
            self.assertIsNone(pool.read(source, failed))
            one = pool.read(source)
            other.replace(source)
            two = pool.read(source)
            self.assertNotEqual(one.tobytes(), two.tobytes())
            self.assertEqual(pool.misses, 4)

    def test_pending(self):
        """Concurrent consumers wait for exactly one decode, without blocking other frames."""
        started, release = Event(), Event()

        def slow(path):
            """Hold a real read until the second thread has requested the same frame."""
            started.set()
            if not release.wait(3):
                raise TimeoutError("Reader did not join")
            return cv2.imread(path)

        decoder = SimpleNamespace(imread=Mock(side_effect=slow))
        with frame_pool.scene_frame_scope(self.folder) as pool, ThreadPoolExecutor(2) as threads:
            first = threads.submit(pool.read, self.paths[0], decoder)
            self.assertTrue(started.wait(2))
            second = threads.submit(pool.read, self.paths[0], decoder)
            try:
                self.assertIsNotNone(pool.read(self.paths[1]))
                deadline = monotonic() + 2
                while pool.joined == 0 and monotonic() < deadline:
                    sleep(.001)
                self.assertEqual(pool.joined, 1)
            finally:
                release.set()
            self.assertIs(first.result(), second.result())
            decoder.imread.assert_called_once()

    def test_consumer_paths(self):
        """Exercise threaded NanoDet preparation, a UI recheck and the depth pass together."""
        samples = [dict(sourceFrame=i, timeMs=100*i, shot=1, objects=True, sectors=False) for i in range(2)]
        detector = Mock(graph=SimpleNamespace(width=1), model_runs=0)
        detector.fork.return_value.prepare_views.return_value = []
        frames = [dict(sourceFrame=0, objects=[dict(label="car", box=[x, .2, .4, .4]) for x in (.1, .3)])]
        depth = Mock(available=True)
        depth.estimate.return_value = None
        depth.report.return_value = {}
        with (frame_pool.scene_frame_scope(self.folder) as pool,
              patch.object(frame_batch, "batch_width", return_value=2),
              patch.object(frame_batch, "is_replacement", return_value=False),
              patch.object(cv2, "imread", wraps=cv2.imread) as decode):
            first = frame_pool.read_frame(self.paths[0])
            batch = list(frame_batch.scene_samples(self.folder, dict(samples=samples, objectSampling="full"),
                                                   detector, set(), False))
            self.assertIs(first, batch[0][3])
            depth_scene.annotate_depth(frames, samples, self.folder, cv2, pilot=depth)
            self.assertIs(first, depth.estimate.call_args.args[0])
            with patch.object(scene_graphic_ui, "graphic_candidate", return_value=0) as graphic:
                scene_graphic_ui._choose_samples(samples, {0: self.paths[0]}, {})
                self.assertIs(first, graphic.call_args.args[0])
            self.assertEqual((decode.call_count, pool.hits), (2, 3))
