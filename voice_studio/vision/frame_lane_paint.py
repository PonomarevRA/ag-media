"""Measure painted lane boundaries on a forward-facing camera image."""

from itertools import product

import cv2
import numpy as np


def paint_mask(raster):
    """Keep bright white or yellow strokes that stand out from the local pavement."""
    lab = cv2.cvtColor(raster, cv2.COLOR_BGR2Lab)
    light, red, yellow = cv2.split(lab)
    background = cv2.GaussianBlur(light, (0, 0), 7)
    contrast = cv2.subtract(light, background)
    white = (light > 157) & (np.abs(red.astype(np.int16) - 128) < 18) & (np.abs(yellow.astype(np.int16) - 128) < 20)
    yellow_paint = (light > 115) & (yellow >= 153) & (red >= 111)
    painted = ((white | yellow_paint) & (contrast >= 13)).astype(np.uint8)
    painted[:round(.53 * len(painted))] = 0
    painted[round(.93 * len(painted)):] = 0
    return painted, yellow_paint, light


def lane_segments(mask):
    """Offer a bounded set of actual paint strokes, with plausible left and right slopes."""
    height, width = mask.shape
    lines = cv2.HoughLinesP(mask, 1, np.pi / 180, max(12, round(.027 * width)),
                            minLineLength=round(.039 * width), maxLineGap=round(.022 * width))
    sides = ([], [])
    if lines is None:
        return sides
    for x1, y1, x2, y2 in lines.reshape(-1, 4)[:160]:
        if abs(y2 - y1) < .055 * height:
            continue
        slope = (x2 - x1) / (y2 - y1)
        if not .24 < abs(slope) < 4:
            continue
        intercept = x1 - slope * y1
        sides[int(slope > 0)].append((slope, intercept))
    return sides


def marking_support(mask, edge, limits):
    """Count occupied bands while accepting dashes between measured paint strokes."""
    slope, intercept = edge
    rows = np.linspace(*limits, 22).astype(int)
    x = np.rint(rows * slope + intercept).astype(int)
    span = max(2, round(.007 * mask.shape[1]))
    nearby = x[:, None] + np.arange(-span, span + 1)
    valid = (nearby >= 0) & (nearby < mask.shape[1])
    values = mask[rows[:, None], nearby.clip(0, mask.shape[1] - 1)] & valid
    return np.flatnonzero(np.any(values, axis=1))


def painted_corridor(raster):
    """Confirm two widening paint boundaries and return their actually measured span."""
    return painted_geometry(raster)[0]


def paint_evidence(raster):
    """Qualify independent paint strokes and retain competing candidates for corridor fitting."""
    mask, yellow, light = paint_mask(raster)
    height, width = mask.shape
    limits = (.55 * height, .92 * height)
    sides = []
    for index, lines in enumerate(lane_segments(mask)):
        qualified = []
        for edge in lines:
            hit = marking_support(mask, edge, limits)
            yellow_count = len(marking_support(yellow, edge, limits)) if index == 0 else 0
            near = edge[0] * limits[1] + edge[1]
            if len(hit) >= 5 and hit[-1] - hit[0] >= 7 and .025 * width < near < .975 * width:
                if (near > .49 * width) == bool(index):
                    qualified.append((len(hit), edge, hit, yellow_count))
        sides.append(sorted(qualified, key=lambda row: row[0], reverse=True)[:5])
    return light, limits, sides


def boundary_points(edge, hit, limits):
    """Return measured stripe endpoints, spanning the first and last observed bands."""
    rows = np.interp(hit[[0, -1]], [0, 21], limits)
    return np.column_stack((edge[0] * rows + edge[1], rows))


def measured_side(candidate, index, limits, light):
    """Publish strong single-side support only if the adjacent pavement is consistent."""
    count, edge, hit, yellow_count = candidate
    if count < 9 and yellow_count < 5:
        return None
    points = boundary_points(edge, hit, limits)
    inner = points + np.array([(.06 if index == 0 else -.06) * light.shape[1], 0.])
    polygon = np.array([points[0], inner[0], inner[1], points[1]])
    if not pavement_lightness(light, polygon):
        return None
    return {"side": ("left", "right")[index], "points": points,
            "basis": "measured-lane-paint", "support": count}


def painted_geometry(raster):
    """Measure a paired road where possible and retain independently observed edges."""
    light, limits, sides = paint_evidence(raster)
    height, width = light.shape
    top_y, bottom_y = limits
    best = None
    for left_candidate, right_candidate in product(*sides):
        left_count, left, left_hit, yellow_count = left_candidate
        right_count, right, right_hit, _ = right_candidate
        tip = (left[1] - right[1]) / (right[0] - left[0])
        first = max(left_hit[0], right_hit[0])
        last = min(left_hit[-1], right_hit[-1])
        # A continuous stripe or repeated dashes on both sides reject isolated diagonal clutter.
        if yellow_count < 4 and min(left_count, right_count) < 9:
            continue
        if not .23 * height < tip < .63 * height or last - first < 7:
            continue
        top, bottom = np.interp([first, last], [0, 21], [top_y, bottom_y])
        far_left, near_left = np.asarray([top, bottom]) * left[0] + left[1]
        far_right, near_right = np.asarray([top, bottom]) * right[0] + right[1]
        if not .035 * width < far_right - far_left < .32 * width:
            continue
        if not .16 * width < near_right - near_left < .78 * width:
            continue
        score = min(left_count, right_count) + .35 * max(left_count, right_count) + .30 * (last - first)
        if best is None or score > best[0]:
            polygon = np.array([[far_left, top], [far_right, top], [near_right, bottom], [near_left, bottom]])
            if not pavement_lightness(light, polygon):
                continue
            best = (score, ("road", polygon, min(.87, .64 + score / 120), [], "paired-lane-paint"),
                    (left_candidate, right_candidate))
    if best is not None:
        boundaries = []
        for index, (count, edge, hit, _) in enumerate(best[2]):
            boundaries.append({"side": ("left", "right")[index], "points": boundary_points(edge, hit, limits),
                               "basis": "measured-lane-paint", "support": count})
        return best[1], boundaries
    boundaries = []
    for index, candidates in enumerate(sides):
        for candidate in candidates:
            if boundary := measured_side(candidate, index, limits, light):
                boundaries.append(boundary)
                break
    return None, boundaries


def pavement_lightness(light, polygon):
    """Reject stroke pairs across high-contrast clutter rather than mostly even pavement."""
    left = np.linspace(polygon[0], polygon[3], 12)[1:-1]
    right = np.linspace(polygon[1], polygon[2], 12)[1:-1]
    across = np.linspace(.2, .8, 5)
    points = left[:, None] + (right - left)[:, None] * across[None, :, None]
    x = points[:, :, 0].astype(int).clip(0, light.shape[1] - 1)
    y = points[:, :, 1].astype(int)
    low, floor, high = np.percentile(light[y, x], (10, 25, 90))
    return floor >= 55 and high - low <= 41
