"""Find candidate road surfaces with widening sides and a different shoulder material."""

from itertools import combinations

import cv2
import numpy as np

from voice_studio.vision.frame_guides import sample_pixels
from voice_studio.vision.frame_trend import confirmed_prefix


def road_edges(lab, gray, diagonal):
    """Recover short ground edges from both brightness and greenery contrast."""
    height = gray.shape[0]
    light = cv2.GaussianBlur(gray, (11, 11), 0)
    green = cv2.GaussianBlur(lab[:, :, 1], (5, 5), 0)
    masks = (cv2.Canny(light, 15, 30), cv2.Canny(green, 4, 9))
    edges = []
    for mask in masks:
        mask[:round(.49 * height)] = 0
        edges.extend(inclined_segments(mask, diagonal))
    return sorted(edges, key=lambda edge: edge[3] - edge[2], reverse=True)[:48]


def inclined_segments(mask, diagonal):
    """Collect steep ground strokes with enough vertical coverage for a channel."""
    height = mask.shape[0]
    segments = cv2.HoughLinesP(mask, 1, np.pi / 180, max(11, round(.018 * diagonal)),
                               minLineLength=round(.037 * diagonal), maxLineGap=round(.037 * diagonal))
    if segments is None:
        return []
    edges = []
    # OpenCV can return either an Nx4 array or an Nx1x4 array.
    for x1, y1, x2, y2 in segments.reshape(-1, 4)[:180]:
        height_span = abs(y2 - y1)
        if height_span < .115 * height or y1 == y2:
            continue
        slope = float((x2 - x1) / (y2 - y1))
        if abs(slope) > 2.5:
            continue
        edges.append((slope, x1 - y1 * slope, min(y1, y2), max(y1, y2)))
    return edges


def road_span(left, right, width, height):
    """Require widening within a vertical span actually seen on both shoulders."""
    top, bottom = max(left[2], right[2]), min(left[3], right[3])
    if bottom - top < .125 * height or bottom < .76 * height:
        return None
    ls, lx = left[:2]
    rs, rx = right[:2]
    if rs - ls < .20:
        return None
    vanishing_y = (rx - lx) / (ls - rs)
    if not -.10 * height <= vanishing_y <= top - .035 * height:
        return None
    top_left, top_right = lx + top * ls, rx + top * rs
    bottom_left, bottom_right = lx + bottom * ls, rx + bottom * rs
    near_width = bottom_right - bottom_left
    if not .03 * width <= bottom_left < bottom_right <= .97 * width:
        return None
    if not .095 * width <= near_width <= .83 * width or top_right - top_left > .83 * near_width:
        return None
    return np.array([[top_left, top], [top_right, top], [bottom_right, bottom], [bottom_left, bottom]])


def consistent_road_material(lab, polygon):
    """Require lateral material continuity across most of nine candidate road sections."""
    # Sample inside both edges, away from grass. Allow shadows and bright
    # markings when the two sides still have a common chromaticity.
    left = np.linspace(polygon[0], polygon[3], 11)[1:-1]
    right = np.linspace(polygon[1], polygon[2], 11)[1:-1]
    fractions = np.linspace(.12, .88, 5)
    points = left[:, None, :] + (right - left)[:, None, :] * fractions[None, :, None]
    strips = sample_pixels(lab, points.reshape(-1, 2)).reshape(len(left), len(fractions), 3)
    spread = np.median(np.ptp(strips[:, :, 0], axis=1))
    chroma_gap = np.linalg.norm(strips[:, 0, 1:] - strips[:, -1, 1:], axis=1)
    if np.count_nonzero(chroma_gap > 20) > len(strips) // 3:
        return False
    return spread < 65 or (spread < 170 and np.median(chroma_gap) <= 12)


def shoulder_contrast(lab, polygon):
    """Compare both inward boundary strips with their immediate outward neighbors."""
    left = np.linspace(polygon[0], polygon[3], 11)[1:-1]
    right = np.linspace(polygon[1], polygon[2], 11)[1:-1]
    offset = np.clip(.17 * (right[:, :1] - left[:, :1]), 4, 17)
    shift = np.column_stack((offset[:, 0], np.zeros(len(offset))))
    inside = np.stack((sample_pixels(lab, left + shift), sample_pixels(lab, right - shift)))
    outside = np.stack((sample_pixels(lab, left - shift), sample_pixels(lab, right + shift)))
    # Asphalt and wet wheel ruts are usually less green than the adjacent grass.
    difference = inside - outside
    greener_shoulders = np.median(difference[:, :, 1], axis=1)
    # Two boundaries enclosing a dark silhouette are not enough to establish a ground surface.
    center_light = np.median(sample_pixels(lab, (left + right) / 2)[:, 0])
    shoulder_light = np.median(outside[:, :, 0], axis=1)
    if center_light < max(55, min(shoulder_light) - 15) or (np.median(difference[:, :, 0], axis=1) < -14).all():
        return 0.
    neutral = np.abs(inside[:, :, 1:] - 128).mean(axis=2)
    if (greener_shoulders >= 2).all() and np.median(neutral) <= 14:
        return float(min(greener_shoulders)) + .35 * float(max(greener_shoulders))
    return 0.


def rut_mask(lab, lower):
    """Select pale road ruts only where the surrounding ground is visibly grassy."""
    if lower[1] > 125 or lower[2] < 132:
        return None
    pale = (lab[:, :, 0] >= lower[0] + 11) & (lab[:, :, 2] <= lower[2] - 4)
    pale[:round(.46 * len(lab))] = False
    return cv2.morphologyEx(pale.astype("uint8") * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def supported_ruts(mask, polygon):
    """Use repeated support along both ruts and stop before a sustained break."""
    left = np.linspace(polygon[3], polygon[0], 13)
    right = np.linspace(polygon[2], polygon[1], 13)
    offset = max(3., .007 * mask.shape[1])

    def hits(track):
        return np.max([sample_pixels(mask, track + [step, 0])
                       for step in (-offset, 0, offset)], axis=0) > 0

    coverage, touches = confirmed_prefix(hits(left) & hits(right))
    if coverage < 7 or touches < 6:
        return None
    top = coverage - 1
    region = np.array([left[top], right[top], right[0], left[0]])
    return region, touches / len(left)


def paired_ruts(mask, diagonal):
    """Prefer one widening pair of pale ruts with support in successive ground bands."""
    height, width = mask.shape
    edges = sorted(inclined_segments(mask, diagonal), key=lambda edge: edge[3] - edge[2], reverse=True)[:32]
    best = None
    for left, right in combinations(sorted(edges), 2):
        polygon = road_span(left, right, width, height)
        if polygon is None or polygon[2, 1] < .88 * height:
            continue
        if observed := supported_ruts(mask, polygon):
            region, support = observed
            size = (region[2, 1] - region[0, 1]) / height
            score = .64 + .16 * support + .20 * size
            if best is None or score > best[2]:
                best = ("road", region, score, [], "paired-ruts-trend")
    return best


def find_road(raster, gray, diagonal):
    """Report one bounded road hypothesis; a pair of lines alone is insufficient."""
    height, width = gray.shape
    lab = cv2.cvtColor(raster, cv2.COLOR_BGR2Lab)
    lower = np.median(lab[round(.60 * height)::3, ::3], axis=(0, 1))
    if lower[0] < 49:
        return None
    mask = rut_mask(lab, lower)
    if mask is not None and (road := paired_ruts(mask, diagonal)):
        return road
    best = None
    for a, b in combinations(road_edges(lab, gray, diagonal), 2):
        left, right = sorted((a, b), key=lambda edge: edge[0])
        polygon = road_span(left, right, width, height)
        if polygon is None:
            continue
        vertical_span = (polygon[2, 1] - polygon[0, 1]) / height
        if vertical_span < .23 or polygon[2, 1] < .87 * height:
            continue
        strength = shoulder_contrast(lab, polygon)
        if strength < 3:
            continue
        score = .60 + min(.15, strength / 80) + min(.14, vertical_span * .5)
        # Prefer longer observations when parallel wheel ruts create several similar pairs.
        if best is None or score > best[2]:
            best = ("road", polygon, score, [], "widening-shoulders-and-material")
    # A rejected corridor must not promote a weaker pair on the same foreground.
    if best is not None and not consistent_road_material(lab, best[1]):
        return None
    return best
