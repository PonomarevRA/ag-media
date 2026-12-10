"""Exercise source time, bounded retention and conservative ROI association."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np

from voice_studio.vision.motion_regions import MotionRegionTracker, Region, links_between


def raster(*boxes):
    """Paint disjoint components on a 320×180 test frame."""
    mask = np.zeros((180, 320), dtype=np.uint8)
    for x, y, width, height in boxes:
        mask[y:y + height, x:x + width] = 255
    return mask


class MotionRegionTests(TestCase):
    """Treat consecutive support as evidence and preserve one-sample candidates."""

    def test_one_sample_is_retained_and_two_adjacent_confirm(self):
        tracker = MotionRegionTracker(320, 180)
        tracker.update(100, raster((40, 50, 14, 14), (140, 20, 12, 8)))
        tracker.update(180, raster((41, 49, 16, 15)))
        tracker.update(260, raster())
        events = tracker.finish()
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0], {
            "startMs": 100, "endMs": 181, "sampleCount": 2, "evidence": "confirmed",
            "box": [41 / 320, 49 / 180, 16 / 320, 15 / 180],
            "representativeMs": 180, "changedPixels": 240,
        })
        self.assertEqual((events[1]["evidence"], events[1]["endMs"]), ("candidate", 101))
        self.assertEqual(events, tracker.finish())

    def test_small_fast_translation_recovers_low_iou_link(self):
        tracker = MotionRegionTracker(320, 180)
        tracker.update(0, raster((40, 50, 14, 14)))
        shifted = Region((50, 50, 14, 14), 196)
        self.assertEqual(links_between(tracker.active, [shifted], allow_nearby=False), {})
        tracker.update(40, raster(shifted.box))
        self.assertEqual(tracker.finish()[0]["sampleCount"], 2)

    def test_ambiguous_bridge_is_not_confirmed(self):
        tracker = MotionRegionTracker(320, 180)
        tracker.update(0, raster((40, 50, 14, 14), (56, 50, 14, 14)))
        tracker.update(40, raster((40, 50, 30, 14)))
        self.assertEqual([event["evidence"] for event in tracker.finish()], ["candidate"] * 3)

    def test_cut_empty_sample_and_gap_break_links(self):
        mask = raster((40, 50, 14, 14))
        tracker = MotionRegionTracker(320, 180)
        tracker.update(0, mask)
        tracker.break_segment()
        tracker.update(40, mask)
        tracker.update(80, raster())
        tracker.update(120, mask)
        tracker.update(390, mask)
        events = tracker.finish()
        self.assertEqual([event["startMs"] for event in events], [0, 40, 120, 390])
        self.assertEqual([event["sampleCount"] for event in events], [1] * 4)

    def test_export_cap_prefers_confirmed(self):
        candidate = raster((40, 50, 20, 20))
        smaller = raster((40, 50, 14, 14))
        tracker = MotionRegionTracker(320, 180)
        with patch("voice_studio.vision.motion_regions.MAX_REPORTED_EVENTS", 1):
            tracker.update(0, candidate)
            tracker.break_segment()
            tracker.update(40, smaller)
            tracker.update(80, smaller)
            events = tracker.finish()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["evidence"], "confirmed")
        self.assertEqual(tracker.dropped, 1)

    def test_reject_wrong_mask_or_repeated_time(self):
        tracker = MotionRegionTracker(320, 180)
        with self.assertRaises(ValueError):
            tracker.update(30, np.zeros((5, 5), dtype=np.uint8))
        with self.assertRaises(ValueError):
            tracker.update(30, raster().astype(float))
        tracker.update(30, raster())
        with self.assertRaises(ValueError):
            tracker.update(30, raster())
