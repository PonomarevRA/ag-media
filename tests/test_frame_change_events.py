"""Check native onset/peak selection and conservative direct-crop routing."""

from copy import deepcopy
from io import BytesIO
from types import SimpleNamespace
from unittest import TestCase, skipIf

from voice_studio.vision.frame_change_events import constrain_events, group_events
from voice_studio.vision.frame_changes import (
    MAX_FRAMES_PER_SECOND, MAX_OBJECT_FRAMES_PER_SECOND, MAX_RECOGNITION_REGIONS, SIDE,
    augment_plan, bound_rows, clock_rows, crop_witnesses, scan_pixels,
)

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None


@skipIf(cv2 is None, "Pixel comparisons run in the visual worker environment")
class EventClockTests(TestCase):
    def test_keep_appearance_and_peak_before_thinning_on_native_clock(self):
        """Retain the real peak and never offer the return frame for direct OCR."""
        frames, samples = self.scan((0, 39, 81, 124, 166, 207, 246), (32, 32, (96, 2), 128, 128, 32, 32))
        dense = list(clock_rows(samples, frames, ()))
        events, omitted = group_events(dense, [])
        event, = events
        self.assertEqual((event["eventStartMs"], event["eventEndMs"]), (81, 207))
        self.assertEqual((event["onsetFrame"], event["peakFrame"]), (2, 3))
        self.assertEqual(event["eventBasis"], "roi-pixel-return")
        self.assertEqual(omitted, 0)
        rows, _ = bound_rows(dense, event_sampling=True)
        row, _, witness = crop_witnesses(rows, event_sampling=True)[0]
        self.assertEqual((row["sourceFrame"], witness["role"]), (3, "peak"))
        self.assertEqual(row["endMs"], 166)

    def test_object_recheck_schedules_unchanged_second_frame_and_excludes_return(self):
        """Review both visible frames even when only the first had changed pixels."""
        clocks, samples = self.scan((0, 39, 81, 124, 166), (32, 96, 96, 32, 32))
        rows = list(clock_rows(samples, clocks, ()))
        events, _ = group_events(rows, [])
        report = {"mode": "objects", "status": "ok", "sampling": "event",
                  "events": events, "rows": rows}
        plan = []
        augment_plan(plan, clocks, set(), report)
        checked = [row for row in plan if row.get("transientObjectChecks")]
        self.assertEqual([(row["sourceFrame"], row["timeMs"]) for row in checked], [(1, 39), (2, 81)])
        self.assertEqual(checked[0]["transientObjectChecks"], checked[1]["transientObjectChecks"])
        self.assertTrue(all(row["changeOnly"] and not row.get("supplementalOnly") for row in checked))

        plan = []
        augment_plan(plan, clocks, {3}, report)
        self.assertFalse(any(row.get("transientObjectChecks") for row in plan))

    def test_crop_recheck_requires_geometric_and_label_agreement(self):
        """Select matching local boxes and reject one-frame and oversized proposals."""
        from voice_studio.vision.transient_object_recheck import confirm_pair

        region = [.4, .4, .1, .1]
        local = {"box": [.42, .41, .06, .08], "label": "cell phone", "score": .51}
        next_local = {**local, "box": [.43, .41, .06, .08], "score": .49}
        broad = {**local, "box": [.36, .36, .26, .25], "score": .80}
        self.assertEqual(confirm_pair(([broad, local], [next_local]), region), (local, next_local))
        self.assertIsNone(confirm_pair(([local], [{**next_local, "label": "remote"}]), region))
        self.assertIsNone(confirm_pair(([local], []), region))
        self.assertIsNone(confirm_pair(([broad], [broad]), region))

    def test_cut_prevents_return_link_for_native_and_editor_boundaries(self):
        """A restored-looking image at a cut is not evidence of disappearance."""
        frames, samples = self.scan((0, 40, 80, 120), (32, 96, 32, 32))
        native = list(clock_rows(samples, frames, (2,)))
        native_events, _ = group_events(native, [80])
        self.assertFalse(native_events[0]["transient"])

        editor = list(clock_rows(samples, frames, ()))
        editor_events, _ = group_events(editor, [])
        self.assertTrue(editor_events[0]["transient"])
        report = {"events": editor_events, "rows": editor}
        constrain_events(report, [80])
        self.assertEqual(report["events"], [])
        self.assertFalse(editor[0]["eventWitnesses"])

    def test_similar_patch_return_after_half_second_is_not_direct_evidence(self):
        """Keep a long hold outside the short-event crop policy."""
        frames, samples = self.scan((0, 40, 80, 550, 590), (32, 96, 96, 32, 32))
        events, _ = group_events(list(clock_rows(samples, frames, ())), [])
        self.assertFalse(any(event["transient"] for event in events))

    def test_rgb_pool_preserves_graphic_history_and_handles_split_reads(self):
        """Read short chunks while keeping sampled rasters alive across ring wraparound."""
        from voice_studio.vision.frame_graphics import GraphicTracker, HISTORY_SIZE, SAMPLE_STEP

        class SplitStream(BytesIO):
            """Imitate a decoder pipe returning fewer bytes than requested."""

            def readinto(self, buffer):
                return super().readinto(buffer[:29_000])

        frame_count = (HISTORY_SIZE + 3) * SAMPLE_STEP
        stride = SIDE * SIDE * 3
        payload = b"".join(bytes([value]) * stride for value in range(frame_count))
        graphics = GraphicTracker()
        stream = SimpleNamespace(stdout=SplitStream(payload))
        samples, supplemental, wide, count, dropped = scan_pixels(stream, 12, graphics)
        self.assertEqual((samples, supplemental, wide, count, dropped), ([], [], 0, frame_count, 0))
        expected = list(range(0, frame_count, SAMPLE_STEP))[-HISTORY_SIZE:]
        self.assertEqual([int(frame[0, 0, 0]) for frame in graphics.history], expected)

        stream = SimpleNamespace(stdout=SplitStream(payload[:stride + 12]))
        with self.assertRaisesRegex(ValueError, "Incomplete video pixel frame"):
            scan_pixels(stream, 12, GraphicTracker())

    def test_region_scratch_keeps_exact_pixel_bounds_and_tile_threshold(self):
        """Diagonally joined tiles preserve tight bounds and exclude under-budget pixels."""
        from voice_studio.vision.frame_changes import FrameChangeScratch, regions_from_mask

        quiet = np.full((SIDE, SIDE), 255, dtype=np.uint8)
        quiet[2, 1:6] = 0
        quiet[25, 22:28] = 0
        quiet[10, 17:21] = 0  # Only four changes in this adjacent tile.
        quiet[65, 66:71] = 0
        regions = [
            {"box": [round(value / SIDE, 5) for value in (1, 2, 27, 24)], "changedPixels": 11},
            {"box": [round(value / SIDE, 5) for value in (66, 65, 5, 1)], "changedPixels": 5},
        ]
        scratch = FrameChangeScratch()
        self.assertEqual(regions_from_mask(quiet, scratch=scratch), regions)
        self.assertEqual(regions_from_mask(np.full_like(quiet, 255), scratch=scratch), [])
        self.assertEqual(regions_from_mask(quiet, scratch=scratch), regions)

    def scan(self, times, shades):
        """Analyze real pixel differences without an external decoder or timestamps."""
        images = []
        for fill in shades:
            shade, step = fill if isinstance(fill, tuple) else (fill, 1)
            image = np.full((SIDE, SIDE, 3), 32, dtype=np.uint8)
            image[100:130, 140:180:step] = shade
            images.append(image)
        graphics = SimpleNamespace(observe=lambda image, index: None)
        stream = SimpleNamespace(stdout=BytesIO(b"".join(image.tobytes() for image in images)))
        samples, _, _, _, _ = scan_pixels(stream, 12, graphics, event_sampling=True)
        return list(enumerate(times)), samples


class EventBudgetTests(TestCase):
    def test_frame_caps_reserve_onset_and_peak_when_slots_fit(self):
        """Two useful witnesses survive dense traffic under the original frame limits."""
        rows = [measured_row(index, index * 20) for index in range(25)]
        for frame in (5, 6):
            rows[frame]["eventWitnesses"] = [witness(1, 100, 160, "onset" if frame == 5 else "peak")]
        for object_rows, limit in ((False, MAX_FRAMES_PER_SECOND), (True, MAX_OBJECT_FRAMES_PER_SECOND)):
            selected, omitted = bound_rows(rows, for_objects=object_rows, event_sampling=True)
            self.assertEqual(len(selected), limit)
            self.assertEqual(omitted, len(rows) - limit)
            self.assertTrue({5, 6} <= {row["sourceFrame"] for row in selected})
            stamps = [row["startMs"] for row in selected]
            self.assertEqual(stamps, sorted(stamps))

    def test_crop_budget_and_source_frame_match_in_both_event_modes(self):
        """Decode one crop per event, keep the cap, and carry exact native duration."""
        rows = []
        for offset in range(MAX_RECOGNITION_REGIONS + 5):
            event = offset * 1000
            onset, peak = (measured_row(len(rows) + step, event + stamp)
                           for step, stamp in enumerate((100, 140)))
            onset["eventWitnesses"] = [witness(offset, event + 100, event + 200, "onset")]
            peak["eventWitnesses"] = [witness(offset, event + 100, event + 200, "peak")]
            rows.extend((onset, peak))

        frames = [(row["sourceFrame"], row["startMs"]) for row in rows]
        plans = []
        for mode in ("event", "event-ocr-reuse"):
            plan = []
            augment_plan(plan, frames, set(), {"status": "ok", "mode": "objects",
                                              "sampling": mode, "rows": deepcopy(rows)})
            self.assertEqual(len(plan), MAX_RECOGNITION_REGIONS)
            for sample in plan:
                region, = sample["changeRecognitionRegions"]
                self.assertTrue(region["transient"])
                self.assertEqual(region["eventRole"], "peak")
                self.assertEqual(region["sampleEndMs"], sample["timeMs"] + 20)
                self.assertTrue(sample["supplementalOnly"])
            plans.append(plan)
        self.assertEqual(*plans)


def measured_row(frame, stamp):
    """Build one compact mock measurement in native clock coordinates."""
    return {"sourceFrame": frame, "startMs": stamp, "endMs": stamp + 20,
            "regions": [{"box": [.2, .2, .1, .1], "changedPixels": 600}]}


def witness(event, start, end, role):
    """Supply proven event provenance independently from the detection fixture."""
    return {"eventId": str(event), "eventStartMs": start, "eventEndMs": end, "eventSamples": 3,
            "eventBasis": "roi-pixel-return", "index": 0, "role": role, "transient": True}
