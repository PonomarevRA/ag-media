"""Fit several vanishing directions, including directions at infinity."""

from dataclasses import dataclass, field
from heapq import heappop, heappush
from itertools import combinations
from math import atan2, degrees, radians

import numpy as np


MAX_FAMILIES = 5
MAX_HYPOTHESES = 96
MAX_DISTANCE = 24
ANGULAR_ERROR = np.sin(radians(1.5))
NEAR_PARALLEL = np.cos(radians(3))


@dataclass(frozen=True)
class Directions:
    """Visible line equations in centered image coordinates scaled by the frame diagonal."""

    midpoints: np.ndarray
    axes: np.ndarray
    normals: np.ndarray
    equations: np.ndarray
    weights: np.ndarray
    lengths: np.ndarray
    _votes: dict = field(default_factory=dict, init=False, compare=False, repr=False)

    @classmethod
    def measure(cls, lines, lengths, center, diagonal):
        """Build unit directions and cap the contribution of any single long edge."""
        midpoints = (lines.mean(axis=1) - center) / diagonal
        axes = (lines[:, 1] - lines[:, 0]) / lengths[:, None]
        normals = np.column_stack((-axes[:, 1], axes[:, 0]))
        equations = np.column_stack((normals, -(normals * midpoints).sum(axis=1)))
        relative = lengths / diagonal
        return cls(midpoints, axes, normals, equations, np.minimum(relative, .16), relative)

    def residuals(self, points):
        """Measure angular error without dehomogenizing distant or infinite points."""
        rays = points[:, None, :2] - self.midpoints * points[:, None, 2, None]
        distance = np.linalg.norm(rays, axis=2)
        errors = np.abs(np.einsum("bni,ni->bn", rays, self.normals))
        along = np.abs(np.einsum("bni,ni->bn", rays, self.axes))
        valid = (distance > .06 * np.abs(points[:, None, 2]))
        valid &= along >= np.abs(points[:, None, 2]) * (self.lengths / 2 - .012)
        return np.divide(errors, distance, out=np.ones_like(errors), where=valid & (distance > 1e-9))

    def independent(self, indices):
        """Prevent duplicate responses on the same border from voting twice."""
        # Refit repeatedly tests the same support set. Keep the order in the key because
        # equal-weight edges use stable sorting. The cache dies with the current frame.
        key = tuple(map(int, indices))
        if key in self._votes:
            return list(self._votes[key])
        selected = []
        for index in sorted(key, key=lambda i: -self.weights[i]):
            delta = self.midpoints[selected] - self.midpoints[index]
            close = np.abs(delta @ self.normals[index]) < .012
            parallel = np.abs(self.axes[selected] @ self.axes[index]) > NEAR_PARALLEL
            if not (close & parallel).any():
                selected.append(int(index))
        if len(self._votes) < 256:
            self._votes[key] = tuple(selected)
        return selected


def candidates(data):
    """Generate two-edge hypotheses with bounded cost, including parallel pairs."""
    first, second = np.triu_indices(len(data.equations), k=1)
    points = np.cross(data.equations[first], data.equations[second])
    lengths = np.linalg.norm(points, axis=1)
    distinct = np.linalg.norm(data.midpoints[first] - data.midpoints[second], axis=1) >= .04
    valid = (lengths > 1e-7) & distinct
    return points[valid] / lengths[valid, None]


def refit(data, pool, point):
    """Refit the shared direction using well-separated lines and soft angular support."""
    for _ in range(2):
        error = data.residuals(point[None])[0]
        support = data.independent(np.flatnonzero(pool & (error <= ANGULAR_ERROR)))
        if len(support) < 4 or np.linalg.norm(np.ptp(data.midpoints[support], axis=0)) < .20:
            return None
        weight = np.sqrt(data.weights[support] / (1 + (error[support] / ANGULAR_ERROR) ** 2))
        _, _, planes = np.linalg.svd(data.equations[support] * weight[:, None], full_matrices=False)
        point = planes[-1]
    error = data.residuals(point[None])[0]
    support = data.independent(np.flatnonzero(pool & (error <= ANGULAR_ERROR)))
    if len(support) < 4 or np.linalg.norm(np.ptp(data.midpoints[support], axis=0)) < .20:
        return None
    score = float(np.sum(data.weights[support] * (1 - .55 * error[support] / ANGULAR_ERROR)))
    return point, support, score


def preference_groups(agrees):
    """Merge groups of lines with shared hypotheses using Jaccard similarity."""
    signatures = [int.from_bytes(bits.tobytes(), "little") for bits in
                  np.packbits(agrees.T, axis=1, bitorder="little")]
    groups = {i: (signature, [i]) for i, signature in enumerate(signatures) if signature}
    # Only the surviving group changes after a merge. Unrelated scores stay valid.
    # Group IDs retain insertion order, so equal similarities use the original tie-break.
    heap = []

    def enqueue(a, b):
        """Keep signatures with each score so stale pairs can be discarded lazily."""
        first, second = groups[a][0], groups[b][0]
        shared = first & second
        if shared:
            overlap = shared.bit_count() / (first | second).bit_count()
            if overlap > .20:
                heappush(heap, (-overlap, a, b, first, second))

    for a, b in combinations(groups, 2):
        enqueue(a, b)
    while heap:
        _, a, b, first, second = heappop(heap)
        if a not in groups or b not in groups or groups[a][0] != first or groups[b][0] != second:
            continue
        _, lines_b = groups.pop(b)
        merged = first & second
        groups[a] = (merged, groups[a][1] + lines_b)
        if merged != first:
            for index in groups:
                if index != a:
                    enqueue(min(index, a), max(index, a))
    return [(signature, members) for signature, members in groups.values() if len(members) >= 4]


def best_fit(data, pool, points, agreements, order):
    """Test distinct line support sets in descending order of angular agreement."""
    seen = set()
    best = None
    for index in order:
        signature = tuple(np.flatnonzero(pool & (agreements[index] > 0)))
        if len(signature) < 4 or signature in seen:
            continue
        seen.add(signature)
        fit = refit(data, pool, points[index])
        if fit is not None and (best is None or fit[2] > best[2]):
            best = fit
    return best


def clustered_fits(data, points, agreements):
    """Fit independent preference groups before the unassigned edges can vote."""
    result = []
    for signature, indices in preference_groups(agreements > 0):
        pool = np.zeros(len(data.equations), dtype=bool)
        pool[indices] = True
        votes = agreements @ (data.weights * pool)
        order = [i for i in range(len(points)) if signature & (1 << i)]
        order.sort(key=lambda i: -votes[i])
        if fit := best_fit(data, pool, points, agreements, order[:MAX_HYPOTHESES]):
            result.append(fit)
    return sorted(result, key=lambda fit: -fit[2])


def fit_families(lines, lengths, height, width):
    """Return disjoint directions, with a shared vote for edges left unassigned."""
    if len(lines) < 4:
        return []
    diagonal = np.hypot(width, height)
    center = np.array([width, height]) / 2
    data = Directions.measure(lines, lengths, center, diagonal)
    points = candidates(data)
    if not len(points):
        return []
    agreements = np.maximum(0., 1 - data.residuals(points) / ANGULAR_ERROR)
    pool = np.ones(len(lines), dtype=bool)
    families = clustered_fits(data, points, agreements)[:MAX_FAMILIES]
    for _, support, _ in families:
        pool[support] = False
    for _ in range(MAX_FAMILIES - len(families)):
        votes = agreements @ (pool * data.weights)
        order = np.argsort(-votes, kind="stable")[:MAX_HYPOTHESES]
        best = best_fit(data, pool, points, agreements, order)
        if best is None:
            break
        point, support, score = best
        pool[data.residuals(point[None])[0] <= ANGULAR_ERROR] = False
        families.append((point, support, score))
    return sorted(families, key=lambda fit: -fit[2])

def serialize_family(fit, center, diagonal, origin, scale, size):
    """Represent finite points and observable parallel directions in source coordinates."""
    point, indices, score = fit
    x, y, w = point
    confidence = min(.97, .48 + .12 * score + .042 * len(indices))
    # Very distant fits are poorly conditioned in image pixels. Report only their observed axis.
    if abs(w) < 1e-9 or np.hypot(x, y) > MAX_DISTANCE * abs(w):
        axis = (degrees(atan2(y * scale[1], x * scale[0])) + 90) % 180 - 90
        return {"kind": "parallel", "angleDeg": round(axis, 3), "support": len(indices),
                "confidence": round(confidence, 3), "edgeIndices": indices}
    raw = (point[:2] / w * diagonal + center + origin) * scale / size
    return {"kind": "finite", "x": round(float(raw[0]), 6), "y": round(float(raw[1]), 6),
            "support": len(indices), "confidence": round(confidence, 3), "edgeIndices": indices}
