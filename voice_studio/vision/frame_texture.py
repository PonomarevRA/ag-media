"""Measure local ground and boundary directions inside visible structural regions."""

from functools import lru_cache

import cv2
import numpy as np


ORIENTATIONS = np.arange(8) * np.pi / 8


@lru_cache(maxsize=1)
def gabor_kernels():
    """Build balanced, unit-energy quadrature filters for directional texture."""
    filters = []
    for direction in ORIENTATIONS:
        pair = []
        for phase in (0., np.pi / 2):
            kernel = cv2.getGaborKernel((13, 13), 2.8, direction + np.pi / 2, 5.5, .65, phase, cv2.CV_32F)
            kernel -= kernel.mean()
            pair.append(kernel / np.linalg.norm(kernel))
        filters.append(pair)
    return filters


class TextureScratch:
    """Own reusable Gabor buffers for one sequential geometry worker."""

    def __init__(self):
        self.shape = None

    def prepare(self, shape):
        """Resize allocations only when the working raster size changes."""
        if self.shape == shape:
            return
        self.shape = shape
        self.resize = np.empty(shape, dtype=np.uint8)
        (self.image, self.real, self.imaginary, self.energy,
         self.horizontal, self.vertical, self.total) = (np.empty(shape, dtype=np.float32) for _ in range(7))
        self.weighted = np.empty(shape, dtype=np.result_type(np.float32, ORIENTATIONS.dtype))

    def field(self, gray):
        """Compute a field whose arrays stay valid until this scratch is reused."""
        factor = min(1., 320 / max(gray.shape))
        height, width = (round(length * factor) for length in gray.shape)
        self.prepare((height, width))
        cv2.resize(gray, None, dst=self.resize, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
        np.divide(self.resize, 255, out=self.image, dtype=np.float32)
        self.horizontal.fill(0)
        self.vertical.fill(0)
        self.total.fill(0)
        for angle, (even, odd) in zip(ORIENTATIONS, gabor_kernels(), strict=True):
            cv2.filter2D(self.image, -1, even, dst=self.real)
            cv2.filter2D(self.image, -1, odd, dst=self.imaginary)
            np.square(self.real, out=self.real)
            np.square(self.imaginary, out=self.imaginary)
            np.add(self.real, self.imaginary, out=self.real)
            cv2.GaussianBlur(self.real, (7, 7), 1.5, dst=self.energy)
            np.multiply(self.energy, np.cos(2 * angle), out=self.weighted)
            self.horizontal += self.weighted
            np.multiply(self.energy, np.sin(2 * angle), out=self.weighted)
            self.vertical += self.weighted
            self.total += self.energy
        scale = np.array((width, height)) / np.array(gray.shape[::-1])
        return self.horizontal, self.vertical, self.total, scale


def orientation_field(gray):
    """Compute an independently owned field for callers without a scratch buffer."""
    return TextureScratch().field(gray)


def texture_bands(gray, polygon, max_deviation, *, field=None):
    """Measure separate ground borders or sides of an enclosure in a shared field."""
    horizontal, vertical, total, scale = field if field is not None else orientation_field(gray)
    a, b, c, d = polygon * scale
    first = np.linspace(a, d, 13)[1:-1]
    second = np.linspace(b, c, 13)[1:-1]
    direction = (first[-1] + second[-1] - first[0] - second[0]) / 2
    centers = (first + second) / 2
    heading = np.arctan2(direction[1], direction[0])
    observations = []
    for left, right, center in zip(first, second, centers, strict=True):
        cross = right - left
        # Both sides must support the direction, independently of the central occluder.
        fractions = np.concatenate((np.linspace(-.10, .19, 7), np.linspace(.81, 1.10, 7)))
        points = left + fractions[:, None] * cross
        x, y = points.round().astype(int).T
        x = x.clip(0, total.shape[1] - 1)
        y = y.clip(0, total.shape[0] - 1)
        votes = np.column_stack((horizontal[y, x], vertical[y, x])).reshape(2, 7, 2).sum(axis=1)
        energy = total[y, x].reshape(2, 7).sum(axis=1)
        strength = np.linalg.norm(votes, axis=1)
        angles = np.arctan2(votes[:, 1], votes[:, 0]) / 2
        separation = abs((angles[0] - angles[1] + np.pi / 2) % np.pi - np.pi / 2)
        if np.any(energy < .018) or np.any(strength < .16 * energy) or separation > np.radians(63):
            observations.append(None)
            continue
        # A band along the left and right edges can diverge with perspective.
        combined = (votes / strength[:, None]).sum(axis=0)
        angle = np.arctan2(combined[1], combined[0]) / 2
        offset = (angle - heading + np.pi / 2) % np.pi - np.pi / 2
        observations.append(None if abs(offset) > max_deviation else (center / scale, offset))
    return observations


def coherent_sections(observations):
    """Accept a turn only after three bands agree, and end at a sustained interruption."""
    sections = []
    current = []
    pending = []
    missing = 0
    direction_tolerance = np.radians(14)
    for row in observations:
        if row is None:
            pending = []
            missing += 1
            if missing == 2:
                if len(current) >= 3:
                    sections.append(current)
                current = []
            continue
        missing = 0
        if not current or abs(row[1] - np.median([item[1] for item in current])) <= direction_tolerance:
            pending = []
            current.append(row)
            continue
        if pending and abs(row[1] - pending[-1][1]) > direction_tolerance:
            pending = []
        pending.append(row)
        if len(pending) == 3:
            if len(current) >= 3:
                sections.append(current)
            current, pending = pending, []
    if len(current) >= 3:
        sections.append(current)
    return sections


def measured_trends(gray, polygon, kind, *, field=None):
    """Return supported local directions sampled inside a previously detected structure."""
    if kind == "fence":
        polygon = polygon[[0, 3, 2, 1]]
    else:
        polygon = polygon[[3, 2, 1, 0]]
    maximum = np.radians(24 if kind == "fence" else 32)
    sections = coherent_sections(texture_bands(gray, polygon, maximum, field=field))
    return [
        (np.stack((rows[0][0], rows[-1][0])), float(np.median([row[1] for row in rows])),
         len(rows)) for rows in sections
    ]
