"""Checks for grouping complete NanoDet requests and isolating temporal history."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import tempfile
from threading import Barrier
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

try:
    import cv2
    import numpy as np
except ImportError:
    np = None
else:
    from voice_studio.vision import nano_batch, nano_service
    from voice_studio.vision.nano_dispatch import ParallelCPU, detections
    from voice_studio.vision.nano_remote import ResidentGPU
    from voice_studio.vision.scene_objects import ObjectDetector


@skipUnless(np is not None, "Requires vision runtime")
class DispatchTests(TestCase):
    """Exercise shared inference with a deterministic per-row output."""

    def setUp(self):
        """Keep real normalization and wire framing, replacing only GPU execution."""
        self.owner = Mock(weights="test", number=0, preloaded=True)
        self.owner.net.backend = "mps"
        self.owner.outputs.backend = "metal"
        self.owner.buffer = np.empty((8, 3, 416, 416), np.float32)
        self.owner.outputs.decode.side_effect = lambda packed, scores: scores
        self.a = nano_batch.Session(self.owner)
        self.b = nano_batch.Session(self.owner)
        self.assertEqual(json.loads(self.a(b"full"))["session"], 1)
        self.assertEqual(json.loads(self.b(b"full"))["session"], 2)

    @staticmethod
    def pack(*scores):
        """Make one differently sized view per score."""
        return nano_service.encode_views([(0, np.zeros((3+i, 6, 3), np.uint8), score)
                                          for i, score in enumerate(scores)])

    def test_per_client_order_counts_and_thresholds(self):
        """Three images enter one forward, each client gets only its own rows."""
        replies = nano_batch.dispatch([(self.a, self.pack(.32, .15)), (self.b, self.pack(.7))])
        self.assertEqual([json.loads(item) for item in replies], [[.32, .15], [.7]])
        self.owner.net.packed.assert_called_once()
        self.assertEqual(len(self.owner.net.packed.call_args.args[0]), 3)
        for session, frames in ((self.a, 2), (self.b, 1)):
            stats = json.loads(session(b"end"))
            self.assertEqual(stats["frames"], frames)
            self.assertEqual(stats["batches"], 1)
            self.assertEqual(stats["coalesced_batches"], 1)
            self.assertEqual(stats["shared_forward_units"], .5)
            self.assertEqual(stats["max_group_views"], 3)

    def test_partial_packet_isolated(self):
        """Truncated data cannot contaminate healthy rows or count against the batch."""
        replies = nano_batch.dispatch([(self.a, self.pack(.2, .6)[:-1]), (self.b, self.pack(.5))])
        self.assertIsNone(replies[0])
        self.assertEqual(json.loads(replies[1]), [.5])
        self.assertEqual(len(self.owner.net.packed.call_args.args[0]), 1)
        self.assertEqual(self.a.frames, 0)
        self.assertEqual(self.b.coalesced_batches, 0)

    def test_hybrid_state_is_private(self):
        """Ending one clip invalidates neither the other prefix nor its statistics."""
        for session in (self.a, self.b):
            session.hybrid = Mock()
            session.hybrid.stats.return_value = {}
            session(b"hybrid")
            self.assertEqual(nano_batch.cost(session, self.pack(.5)), 0)
        self.assertIsNot(self.a.current, self.b.current)
        nano_batch.dispatch([(self.a, self.pack(.7))])
        self.a(b"end")
        self.b.hybrid.reset.assert_called_once()
        self.b.hybrid.packed.assert_not_called()
        self.assertEqual(self.b.frames, 0)


@skipUnless(np is not None and os.getenv("AG_MEDIA_RESIDENT_REAL") == "1", "Requires installed GPU and SDK")
class ConcurrentTests(TestCase):
    """Run two independent socket clients against a real device and model."""

    def test_two_clients_share_gpu_batches(self):
        """Compare client-local predictions and confirm at least one physical shared forward."""
        cv2.setNumThreads(1)
        detector = ObjectDetector(Path(os.environ["AG_MEDIA_LOOP_MODEL"]))
        folder = self.enterContext(tempfile.TemporaryDirectory(dir="/tmp"))
        self.enterContext(patch.dict(os.environ, AG_MEDIA_GPU_BATCH="1"))
        lanes = []
        with ThreadPoolExecutor(max_workers=2) as pool:
            try:
                for _ in range(2):
                    lanes.append(ResidentGPU(detector, 4, 1, Path(folder)))
                self.assertEqual(lanes[0].info["pid"], lanes[1].info["pid"])
                barrier = Barrier(2)
                images = np.random.default_rng(347).integers(0, 256, (2, 96, 140, 3), np.uint8)
                entries = [[(images[0], False, .32)], [(images[1], False, .15)]]
                cpu = ParallelCPU(detector, 1)
                self.addCleanup(cpu.close)
                expected = [detections(cpu(group)) for group in entries]

                def run(index):
                    """Release the clients simultaneously for each independent pair."""
                    barrier.wait(timeout=5)
                    return detections(lanes[index](entries[index]))

                for _ in range(6):
                    self.assertEqual(list(pool.map(run, (0, 1))), expected)
            finally:
                for lane in lanes:
                    lane.close()
        for lane in lanes:
            self.assertGreater(lane.info["coalesced_batches"], 0)
            self.assertEqual(lane.info["max_group_clients"], 2)
            self.assertEqual(lane.info["frames"], 6)
            self.assertLess(lane.info["shared_forward_units"], 6)
