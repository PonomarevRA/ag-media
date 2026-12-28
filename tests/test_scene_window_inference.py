"""Exercise early NanoDet dispatch, validation and recovery without requiring weights."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from voice_studio.core.analysis_cancel import AnalysisCancelled, analysis_cancellation
from voice_studio.vision.scene import window_inference as windows

try:
    import cv2
    import numpy as np
except ModuleNotFoundError:
    cv2 = None
else:
    from voice_studio.vision import frame_batch, scene_objects


class WindowScheduling(unittest.TestCase):
    """Verify partial arrivals, local abandonment and request cancellation."""

    def test_out_of_order(self):
        """Only a ready core may issue work, regardless of arrival order and scan overlap."""
        root = Path(self.enterContext(TemporaryDirectory()))
        rows = [dict(timeMs=i * 100, objects=i != 1, supplementalOnly=i == 3) for i in range(4)]
        plan = dict(rows=rows, windows=[[0, 200], [200, 400]])
        (root / "1").touch()
        stream = windows._ready_rows(root, plan)
        self.assertEqual(next(stream), (2, rows[2]))
        (root / "0").touch()
        self.assertEqual(list(stream), [(0, rows[0])])

    def test_abandon(self):
        """Local retirement should skip work and a cancelled upload must still raise."""
        cancel = Event()
        cancel.set()
        state = dict(cancel=cancel, workers=[], plan=[])
        child = Mock()
        child.poll.return_value = None
        self.assertFalse(windows._monitor(child, None, state))
        signal = Event()
        with analysis_cancellation(signal):
            signal.set()
            with self.assertRaises(AnalysisCancelled):
                windows._monitor(child, None, state)

    def test_stop_last_mask(self):
        """Publish a stop marker once the wait for masks has ended."""
        root = Path(self.enterContext(TemporaryDirectory()))
        worker = SimpleNamespace(scene_masks={7: {"timeline": {}}})
        child = Mock()
        child.poll.return_value = None
        child.wait.return_value = 0
        state = dict(workers=[worker], plan=[(10, 20, 7, 25)], cancel=Event())
        self.assertTrue(windows._monitor(child, root, state))
        self.assertTrue((root / "stop").is_file())
        child.wait.assert_called_once_with(timeout=.4)


@unittest.skipIf(cv2 is None, "Requires the vision runtime")
class WindowReuse(unittest.TestCase):
    """Use exact JPEGs and deterministic proposals to test both sides of the worker boundary."""

    def setUp(self):
        """Prepare two distinct images, an identified model and one ready window."""
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.root = self.folder / "early-objects"
        self.root.mkdir()
        self.source = self.folder / "clip.avi"
        self.source.write_bytes(b"video")
        weights = self.folder / "model"
        weights.write_bytes(b"model")
        self.detector = Mock(graph=None, portable=None, weights=weights, outputs=["output"], model_runs=0)
        self.detector.fork.return_value = self.detector
        self.detector.prepare_views.side_effect = self.predict
        self.rows = [dict(objects=True, timeMs=i*100, sourceFrame=3*i, sectors=False, shot=0) for i in range(2)]
        for i in range(2):
            image = np.full((120, 180, 3), 20 + i, np.uint8)
            self.assertTrue(cv2.imwrite(str(self.folder / f"{i:04}.jpg"), image))
        inputs = ["-i", str(self.source)]
        self.request = dict(scrollInputs=inputs, samples=self.rows, objectSampling="basic", earlyObjects=str(self.root))
        plan = dict(inputs=inputs, source=windows.identity(self.source), windows=[[0, 200]],
                    sampling="basic", track=False, rows=self.rows)
        (self.root / "plan").write_text(json.dumps(plan))
        (self.root / "0").touch()
        self.enterContext(patch.dict(os.environ, AG_MEDIA_TEMPORAL="", AG_MEDIA_NANODET_BATCH="1"))
        self.enterContext(patch.object(windows, "is_replacement", return_value=False))
        with patch.object(scene_objects, "ObjectDetector", return_value=self.detector), patch.object(cv2, "setNumThreads"):
            windows._run(self.root)
        self.assertEqual(self.detector.prepare_views.call_count, 2)
        self.detector.prepare_views.reset_mock()

    def predict(self, image, sectors, threshold):
        """Produce mutable boxes like the ordinary detector's prefetch lane."""
        return [(v, threshold, [{"box": [.1, .2, .3, .4]}]) for v in scene_objects.primary_views(image, sectors)]

    def test_immutable(self):
        """Box edits stay local, and settings, native keys or decoded pixel changes miss."""
        rows = windows.read_results(self.request, self.detector, False)
        sample = self.rows[0]
        image = cv2.imread(str(self.folder / "0000.jpg"))
        first = windows.restore_views(rows, sample, image, False, .32)
        first[0][2][0]["box"][0] = 1
        again = windows.restore_views(rows, sample, image, False, .32)
        self.assertEqual(again[0][2][0]["box"][0], .1)
        self.assertIsNone(windows.restore_views(rows, sample, image, True, .32))
        self.assertIsNone(windows.restore_views(rows, sample, image, False, .24))
        for key in ("timeMs", "sourceFrame"):
            other = dict(sample, **{key: 11})
            self.assertIsNone(windows.restore_views(rows, other, image, False, .32))
        image[0, 0, 0] += 1
        self.assertIsNone(windows.restore_views(rows, sample, image, False, .32))

    def test_changed_inputs(self):
        """Reject different sampling, model, source, tracking and decoder configuration."""
        read = windows.read_results
        self.assertFalse(read(dict(self.request, objectSampling="shot-tiles"), self.detector, False))
        self.assertFalse(read(dict(self.request, scrollInputs=[str(self.source)]), self.detector, False))
        self.assertFalse(read(self.request, self.detector, True))
        with patch.dict(os.environ, AG_MEDIA_TEMPORAL="metal"):
            self.assertFalse(read(self.request, self.detector, False))
        with patch.object(self.detector, "weights", self.source):
            self.assertFalse(read(self.request, self.detector, False))
        self.source.write_bytes(b"replacement")
        self.assertFalse(read(self.request, self.detector, False))

    def test_serial(self):
        """Reuse one serial result and clear unconsumed views before a changed frame."""
        (self.folder / "0001.jpg").write_bytes((self.folder / "0000.jpg").read_bytes())
        with patch.object(frame_batch, "batch_width", return_value=1):
            stream = frame_batch.scene_samples(self.folder, self.request, self.detector, set(), False)
            self.assertEqual(next(stream)[0], 0)
            self.assertEqual(len(self.detector.prepared), 1)
            self.assertEqual(next(stream)[0], 1)
            self.assertEqual(self.detector.prepared, [])
            self.assertEqual(list(stream), [])
            self.detector.fork.assert_not_called()

    def test_fallback(self):
        """A replaced JPEG alone needs a new forward. A damaged cache retries both."""
        (self.folder / "0001.jpg").write_bytes((self.folder / "0000.jpg").read_bytes())
        with patch.object(frame_batch, "batch_width", return_value=2):
            for expected in [1, 2]:
                stream = frame_batch.scene_samples(self.folder, self.request, self.detector, set(), False)
                self.assertEqual([row[0] for row in stream], [0, 1])
                self.assertEqual(self.detector.prepare_views.call_count, expected)
                self.detector.prepare_views.reset_mock()
                (self.root / "results").write_bytes(b"truncated")
