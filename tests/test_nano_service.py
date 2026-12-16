"""Transport, ordering, scene lifetime and error boundaries for the GPU service."""
import json
import os
from pathlib import Path
from unittest import TestCase, skipUnless
from unittest.mock import Mock

try:
    import cv2
    import numpy as np
except ImportError:
    np = None
else:
    from voice_studio.vision import nano_service as service
    from voice_studio.vision.nano_remote import ResidentGPU
    from voice_studio.vision.nano_endpoint import server_directory
    from voice_studio.vision.scene_objects import DetectorInputScratch, ObjectDetector
    from voice_studio.vision.nano_dispatch import ParallelCPU, detections


@skipUnless(np is not None, "Requires vision runtime")
class WireTests(TestCase):
    """Check the compact view representation against scalar normalization."""

    def test_crops_and_shape_changes(self):
        """Strided views and padding from earlier images must not leak into this batch."""
        data = np.random.default_rng(61).integers(0, 256, (416, 416, 3), np.uint8)
        entries = [(0, data, .32), (1, data[::2, ::3], .15), (1, data[:, 6:12], .25)]
        slots = np.empty((8, 3, 416, 416), np.float32)
        values, scores = service.read_views(service.encode_views(entries), DetectorInputScratch(), slots)
        self.assertEqual(scores, [.32, .15, .25])
        for i, (_, image, _) in enumerate(entries):
            h, w = image.shape[:2]
            ref = DetectorInputScratch().prepare(image, (416-w)//2, (416-h)//2)
            np.testing.assert_array_equal(values[i], ref[0])

    def test_invalid_packets(self):
        """Reject unknown lengths, nonfinite settings, trailing data and oversized frames."""
        view = np.ones((32, 32, 3), np.uint8)
        good = service.encode_views([(0, view, .32)])
        slots = np.empty((1, 3, 416, 416), np.float32)
        for packet in (b"", b"\x00", b"\x01", b"\x09", good[:-1], good+b"x",
                       b"\x01"+service.VIEW.pack(1, 1, float("nan"))+b"123"):
            with self.assertRaises(ValueError):
                service.read_views(packet, DetectorInputScratch(), slots)
        for image in (view[:, :0], view[:, :, :2], view.astype(np.float32), np.zeros((417, 1, 3), np.uint8)):
            with self.assertRaises(ValueError):
                service.encode_views([(0, image, .32)])

    def test_independent_session_reset(self):
        """A new handshake invalidates an unfinished earlier stream before any calculation."""
        worker = service.Handler.__new__(service.Handler)
        worker.hybrid = Mock()
        worker.hybrid.stats.return_value = {"partial_runs": 18}
        worker.net = Mock(backend="mps")
        worker.number = 0
        worker.preloaded = False
        worker.current = None
        with self.assertRaises(ValueError):
            worker(b"data")
        self.assertEqual(json.loads(worker(b"hybrid"))["session"], 1)
        self.assertEqual(json.loads(worker(b"full"))["session"], 2)
        self.assertEqual(worker.hybrid.reset.call_count, 2)
        self.assertIs(worker.current, worker.net)


@skipUnless(np is not None and os.getenv("AG_MEDIA_RESIDENT_REAL") == "1", "Requires installed GPU and SDK")
class QueueTests(TestCase):
    """Verify an actual server across sequential requests and a final short batch."""

    def test_two_connections(self):
        """Detect with one resident model, including tiled views and a changed threshold."""
        cv2.setNumThreads(1)
        detector = ObjectDetector(Path(os.environ["AG_MEDIA_LOOP_MODEL"]))
        images = np.random.default_rng(71).integers(0, 256, (3, 240, 330, 3), np.uint8)
        entries = [(images[0], False, .32), (images[1], True, .32), (images[2], False, .15)]
        cpu = ParallelCPU(detector, 2)
        self.addCleanup(cpu.close)
        expected = detections(cpu(entries))
        directory = Path(server_directory())
        previous = None
        for hybrid in (False, True):
            lane = ResidentGPU(detector, 4, 2, directory, hybrid=hybrid)
            try:
                self.assertEqual(detections(lane(entries)), expected)
            finally:
                lane.close()
            self.assertEqual(lane.calls, 2)
            if previous:
                self.assertEqual(lane.info["pid"], previous["pid"])
                self.assertEqual(lane.info["session"], previous["session"]+1)
                self.assertTrue(lane.info["hybrid"]["active"])
            previous = lane.info
