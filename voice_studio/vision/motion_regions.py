"""Group consecutive local motion measurements on the source-video clock."""

from dataclasses import dataclass
from heapq import heappush, heapreplace
from math import hypot

import cv2
import numpy as np

from voice_studio.vision.frame_change_events import overlap


MAX_REGIONS_PER_SAMPLE = 12
MAX_REPORTED_EVENTS = 512
MAX_LINK_GAP_MS = 250
MIN_IOU = .25


@dataclass(frozen=True, slots=True)
class Region:
    """One measured component in analysis raster coordinates."""

    box: tuple[int, int, int, int]
    pixels: int


@dataclass(slots=True)
class Event:
    """A local event with consecutive witnesses and one representative component."""

    sequence: int
    first: int
    last: int
    latest: Region
    representative: Region
    representative_ms: int
    samples: int = 1

    def observe(self, stamp, region):
        """Advance the last witness and keep the largest measured component."""
        self.last = stamp
        self.latest = region
        self.samples += 1
        if region.pixels > self.representative.pixels:
            self.representative = region
            self.representative_ms = stamp

    def as_wire(self, width, height):
        """Return the half-open bounds of sampled evidence and a normalized ROI."""
        x, y, w, h = self.representative.box
        return {
            "startMs": self.first,
            "endMs": self.last + 1,
            "sampleCount": self.samples,
            "evidence": "confirmed" if self.samples >= 2 else "candidate",
            "box": [x / width, y / height, w / width, h / height],
            "representativeMs": self.representative_ms,
            "changedPixels": self.representative.pixels,
        }


def nearby(first, second):
    """Allow small displacements only for similarly sized, nearby components."""
    x, y, w, h = first
    a, b, u, v = second
    if max(w, u) > 1.6 * min(w, u) or max(h, v) > 1.6 * min(h, v):
        return False
    center_distance = hypot(x + w / 2 - a - u / 2, y + h / 2 - b - v / 2)
    return center_distance <= min(24, .82 * hypot(min(w, u), min(h, v)))


def project_box(box, matrix, width, height):
    """Map a prior component into the current raster without moving its source witness."""
    x, y, w, h = box
    a, b, tx = matrix[0]
    c, d, ty = matrix[1]
    corners = [(a * px + b * py + tx, c * px + d * py + ty)
               for px, py in ((x, y), (x + w, y), (x, y + h), (x + w, y + h))]
    left = max(0., min(point[0] for point in corners))
    top = max(0., min(point[1] for point in corners))
    right = min(width, max(point[0] for point in corners))
    bottom = min(height, max(point[1] for point in corners))
    return (left, top, right - left, bottom - top) if left < right and top < bottom else None


def links_between(prior, current, *, allow_nearby=True, projected=None):
    """Link reciprocal single matches, prioritizing measured overlap."""
    old_options = [[] for _ in prior]
    new_options = [[] for _ in current]
    previous_boxes = [event.latest.box for event in prior] if projected is None else projected
    for old_index, box in enumerate(previous_boxes):
        if box is None:
            continue
        for new_index, region in enumerate(current):
            if overlap(box, region.box) >= MIN_IOU:
                old_options[old_index].append(new_index)
                new_options[new_index].append(old_index)

    if allow_nearby:
        # An endpoint with ambiguous overlap cannot fall back to distance.
        open_old = [i for i, options in enumerate(old_options) if not options]
        open_new = [i for i, options in enumerate(new_options) if not options]
        for old_index in open_old:
            box = previous_boxes[old_index]
            if box is None:
                continue
            for new_index in open_new:
                if nearby(box, current[new_index].box):
                    old_options[old_index].append(new_index)
                    new_options[new_index].append(old_index)

    matches = {}
    for old_index, options in enumerate(old_options):
        if len(options) == 1 and len(new_options[options[0]]) == 1:
            matches[options[0]] = old_index
    return matches


class MotionRegionTracker:
    """Confirm adjacent observations conservatively and bound retained events."""

    def __init__(self, width, height):
        """Allocate one reusable label raster for a fixed analysis resolution."""
        if width < 1 or height < 1:
            raise ValueError("Motion raster dimensions must be positive")
        self.width = width
        self.height = height
        self.labels = np.empty((height, width), dtype=np.int32)
        self.minimum_pixels = max(8, width * height // 4800)
        self.last_stamp = None
        self.active = []
        self.kept = []
        self.next_sequence = 0
        self.dropped = 0

    def _components(self, mask):
        """Retain the largest localized components in deterministic raster order."""
        if cv2.countNonZero(mask) < self.minimum_pixels:
            return []
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask, labels=self.labels, connectivity=8)
        minimum = self.minimum_pixels
        maximum_footprint = self.width * self.height * .40
        eligible = []
        for row in stats[1:]:
            x, y, w, h, pixels = map(int, row)
            if pixels >= minimum and w * h <= maximum_footprint:
                eligible.append(Region((x, y, w, h), pixels))
        eligible.sort(key=lambda region: (-region.pixels, region.box[1], region.box[0]))
        return eligible[:MAX_REGIONS_PER_SAMPLE]

    def _close(self, event):
        """Prefer confirmed support and larger representatives when the export is full."""
        rank = (event.samples >= 2, min(event.samples, 5), event.representative.pixels, -event.sequence)
        if len(self.kept) < MAX_REPORTED_EVENTS:
            heappush(self.kept, (rank, event))
        else:
            self.dropped += 1
            if rank > self.kept[0][0]:
                heapreplace(self.kept, (rank, event))

    def break_segment(self):
        """Close all active evidence before a cut, unreliable observation, or gap."""
        for event in self.active:
            self._close(event)
        self.active.clear()

    def update(self, timestamp_ms, mask, *, previous_to_current=None):
        """Consume one eligible mask in strictly increasing source time order."""
        if mask.dtype != np.uint8 or mask.shape != self.labels.shape:
            raise ValueError("Motion mask must be uint8 with the configured raster shape")
        stamp = int(timestamp_ms)
        if stamp != timestamp_ms or stamp < 0:
            raise ValueError("Motion samples need a nonnegative integer timestamp")
        if self.last_stamp is not None:
            gap = stamp - self.last_stamp
            if gap <= 0:
                raise ValueError("Motion sample timestamps must increase")
            if gap > MAX_LINK_GAP_MS:
                self.break_segment()
        self.last_stamp = stamp

        current = self._components(mask)
        projected = None
        if previous_to_current is not None:
            projected = [project_box(event.latest.box, previous_to_current, self.width, self.height)
                         for event in self.active]
        matches = links_between(self.active, current, projected=projected)
        next_events = []
        for index, region in enumerate(current):
            prior = matches.get(index)
            if prior is None:
                event = Event(self.next_sequence, stamp, stamp, region, region, stamp)
                self.next_sequence += 1
            else:
                event = self.active[prior]
                event.observe(stamp, region)
            next_events.append(event)
        linked = set(matches.values())
        for index, event in enumerate(self.active):
            if index not in linked:
                self._close(event)
        self.active = next_events

    def finish(self):
        """Finalize the last segment and export bounded events by time and sequence."""
        self.break_segment()
        events = sorted((event for _, event in self.kept), key=lambda event: (event.first, event.sequence))
        return [event.as_wire(self.width, self.height) for event in events]
