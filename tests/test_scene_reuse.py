"""Check UI frame reuse without invoking OCR or detector models."""

import os
import unittest
from concurrent.futures import Future
from unittest.mock import Mock, patch

try:
    import cv2
    import numpy as np
except ModuleNotFoundError:
    cv2 = None
else:
    from voice_studio.vision import scene_prefetch as prefetch
    from voice_studio.vision.graphic_ui_details import graphic_candidate, graphic_layout
    from voice_studio.vision.scene_graphic_ui import _choose_samples


@unittest.skipIf(cv2 is None, "requires vision runtime")
@patch.dict(os.environ, AG_MEDIA_PILOT="1", AG_MEDIA_UI_PREFETCH="1")
class SceneReuseTests(unittest.TestCase):
    def setUp(self):
        """Prepare a small timeline with two independent captions per sample."""
        self.image = np.zeros((96, 220, 3), dtype=np.uint8)
        self.samples = [dict(timeMs=i, shot=0, sourceFrame=i) for i in range(3)]
        self.paths = {i: f"{i}.jpg" for i in range(3)}
        self.lines = [{"text": "left", "box": (0.1, 0.4, 0.1, 0.1)},
                      {"text": "right", "box": (0.6, 0.4, 0.1, 0.1)}]

    def test_current_captions_can_promote_zero_tile_frame(self):
        with prefetch.graphic_prefetch(True) as work:
            work.submit("1.jpg", self.image)
            counts = work.finish()
        self.assertEqual(counts, {"1.jpg": 0})
        with patch.object(cv2, "imread", return_value=self.image) as read:
            original = _choose_samples(self.samples, self.paths, {1: self.lines})
            read.reset_mock()
            cached = _choose_samples(self.samples, self.paths, {1: self.lines}, counts)
            self.assertEqual(cached, original)
            self.assertEqual(cached, [self.samples[1]])
            self.assertEqual([entry.args[0] for entry in read.call_args_list], ["0.jpg", "2.jpg"])

    def test_large_image_and_late_labels(self):
        image = np.tile(self.image, (2, 6, 1))
        image[40:90, ::2] = 255
        with prefetch.graphic_prefetch(True) as work:
            work.submit("frame", image)
            counts = work.finish()
        for lines in [[], self.lines]:
            self.assertEqual(graphic_layout(counts["frame"], lines), graphic_candidate(image, lines))

    def test_no_blocking_on_full_queue_or_failed_work(self):
        pool = Mock()
        pending = Future()
        pool.submit.return_value = pending
        work = prefetch.TileCounts(pool)
        for path in self.paths.values():
            work.submit(path, self.image)
        self.assertEqual(pool.submit.call_count, prefetch.MAX_PENDING)
        pending.set_exception(RuntimeError("worker unavailable"))
        self.assertEqual(work.finish(), {})

    def test_policy_and_pixel_limit(self):
        with prefetch.graphic_prefetch(False) as work:
            self.assertIsNone(work)
        with patch.dict(os.environ, AG_MEDIA_UI_PREFETCH="0"), prefetch.graphic_prefetch(True) as work:
            self.assertIsNone(work)
        with patch.object(prefetch, "MAX_PIXELS", 64), prefetch.graphic_prefetch(True) as work:
            work.submit("image", self.image)
            self.assertEqual(work.finish(), {})
            self.assertEqual(work.peak, 0)
