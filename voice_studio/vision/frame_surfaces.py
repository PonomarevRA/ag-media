"""Propose structural surfaces from measured edges and local material evidence."""

from itertools import combinations

import cv2
import numpy as np

from voice_studio.vision.frame_guides import sample_pixels
from voice_studio.vision.frame_fences import fence_candidate, roadside_boundary
from voice_studio.vision.frame_road import find_road


def box_points(left, top, right, bottom):
    """List the four corners of a local image patch in drawing order."""
    return np.array([[left, top], [right, top], [right, bottom], [left, bottom]])


def window_crosspiece(lines, indices, x1, x2, top, bottom, height, *, boundary=False):
    """Allow a mullion to split a crossbar if both pieces follow the same line."""
    samples = np.linspace(x1, x2, 21)
    portions = {}
    for index in indices:
        a, b = sorted(lines[index], key=lambda point: point[0])
        if min(b[0], x2) <= max(a[0], x1):
            continue
        middle = (a[1] + b[1]) / 2
        if boundary:
            margin_above = margin_below = .035 * height
        else:
            margin_above, margin_below = .15 * height, .085 * height
        if top - margin_above <= middle <= bottom + margin_below:
            portions[int(index)] = (a, b, (a[0] <= samples) & (samples <= b[0]))
    for index, (a, b, observed) in portions.items():
        if observed.mean() >= .45:
            return [index]
        slope = (b[1] - a[1]) / (b[0] - a[0])
        for other, (u, v, extra) in portions.items():
            if index >= other:
                continue
            distance = np.abs(np.array([u[1], v[1]]) - (a[1] + (np.array([u[0], v[0]]) - a[0]) * slope))
            if distance.max() <= .028 * height and (observed | extra).mean() >= .53:
                return [index, other]
    return []


def screen_like_pane(gray, left, right, top, bottom):
    """Check for rows of sharp glyphs on a flat page or beside a full-height split."""
    height, width = gray.shape
    x1, x2 = round(left), round(right)
    y1, y2 = round(top), round(bottom)
    # A toolbar or a scroll break can split the same screen into shorter panes.
    # Extend the text check only along a measured, high-contrast vertical seam.
    seam = False
    for edge in (x1, x2):
        if 3 <= edge < width - 3:
            strip = gray[::3, edge - 3:edge + 4]
            contrast = np.ptp(strip, axis=1)
            if np.count_nonzero(contrast >= 36) >= .65 * len(strip):
                seam = True
                y1, y2 = 0, height
                # A tile can share the inner edge of a side panel. Include the
                # rest of that panel, never the opposite half of the frame.
                if edge == x1 and x1 > width / 2:
                    x2 = width
                elif edge == x2 and x2 < width / 2:
                    x1 = 0
                break
    # A toolbar can supply a convincing crosspiece. Sample inside the frame,
    # ignoring the two borders and keeping the scan independent of OCR.
    step = max(1, (y2 - y1) // 96)
    patch = gray[y1 + 2:y2 - 2:step, x1 + 3:x2 - 3]
    if min(patch.shape) < 8:
        return False
    jumps = cv2.absdiff(patch[:, 1:], patch[:, :-1])
    # Smaller panels can fit fewer characters. Count both sides of a stroke.
    min_jumps = max(5, min(10, patch.shape[1] // 18))
    dense = np.count_nonzero(jumps >= 35, axis=1) >= min_jumps
    if np.count_nonzero(dense) < max(3, .08 * len(patch)):
        return False
    # Thin horizontal lines and mullions alone do not establish a screen.
    return seam or np.count_nonzero(patch >= 225) >= .42 * patch.size


def pane_on_face(left, right, top, bottom, face_bounds):
    """Reject a pane largely contained in a tracked face, allowing partial occlusion."""
    for x1, y1, x2, y2 in face_bounds:
        overlap_x = max(0., min(right, x2) - max(left, x1))
        overlap_y = max(0., min(bottom, y2) - max(top, y1))
        if overlap_x * overlap_y >= .65 * (right - left) * (bottom - top):
            return True
    return False


def window_candidates(raster, gray, lines, *, structural, face_bounds=()):
    """Look for bright enclosed panes with two uprights and a measured crosspiece."""
    height, width = gray.shape
    delta = np.abs(lines[:, 1] - lines[:, 0])
    vertical = np.flatnonzero((delta[:, 1] >= .14 * height) & (delta[:, 0] < .15 * delta[:, 1]))
    crosspieces = np.flatnonzero((delta[:, 0] >= .06 * width) & (delta[:, 1] < .28 * delta[:, 0]))
    candidates = []
    for first, second in combinations(vertical[:18], 2):
        left, right = sorted((first, second), key=lambda index: lines[index, :, 0].mean())
        x1, x2 = lines[[left, right], :, 0].mean(axis=1)
        span = x2 - x1
        top = max(lines[left, :, 1].min(), lines[right, :, 1].min())
        bottom = min(lines[left, :, 1].max(), lines[right, :, 1].max())
        if not .095 * width <= span <= .48 * width or bottom - top < .17 * height:
            continue
        if pane_on_face(x1, x2, top, bottom, face_bounds):
            continue
        sample_y = np.linspace(top, bottom, 11)[1:-1]
        center = np.column_stack((np.full(len(sample_y), (x1 + x2) / 2), sample_y))
        interior_points = np.concatenate([center + [offset * span, 0]
                                          for offset in (-.28, -.12, .12, .28)])
        inner = sample_pixels(gray, interior_points)
        color_span = np.median(np.ptp(sample_pixels(raster, interior_points), axis=1))
        outer_left = sample_pixels(gray, center + [-span / 2 - min(10, .14 * span), 0])
        outer_right = sample_pixels(gray, center + [span / 2 + min(10, .14 * span), 0])
        brightness = float(np.median(inner))
        contrast = brightness - max(np.median(outer_left), np.median(outer_right))
        if brightness < 118 or contrast < 19 or color_span > 92:
            continue
        if cross := window_crosspiece(lines, crosspieces, x1, x2, top, bottom, height):
            if screen_like_pane(gray, x1, x2, top, bottom):
                continue
            score = .53 + min(.15, contrast / 240) + min(.15, (brightness - 118) / 270)
            score += .19 * (bottom - top) / height + .08 * span / width
            indices = [int(left), int(right), *cross]
            basis = "bright-pane-between-frame-edges"
            if structural:
                upper = window_crosspiece(lines, crosspieces, x1, x2, top, top, height, boundary=True)
                lower = window_crosspiece(lines, crosspieces, x1, x2, bottom, bottom, height, boundary=True)
                if upper and lower and not set(upper).intersection(lower):
                    indices = list(dict.fromkeys([int(left), int(right), *upper, *lower]))
                    basis = "closed-window-frame"
                    score += .06
            candidates.append(("window", box_points(x1, top, x2, bottom), min(.98, score), indices, basis))
    return sorted(candidates, key=lambda row: -row[2])[:1]


def tabletop_candidates(gray, lines, corners):
    """Recognize a partial tabletop where two tapered sides meet around a visible top."""
    height, width = gray.shape
    candidates = []
    for point, indices, confidence in corners:
        x, y = point
        if confidence < .60 or not .57 * height <= y <= .95 * height:
            continue
        near, far = [max(lines[index] - point, key=np.linalg.norm) for index in indices]
        if near[0] * far[0] <= 0 or min(abs(near[0]), abs(far[0])) < .049 * width:
            continue
        slopes = sorted((near[1] / near[0], far[1] / far[0]))
        if not (-.58 <= slopes[0] < -.05 and .045 < slopes[1] <= .58):
            continue
        dx = np.copysign(min(abs(near[0]), abs(far[0])), near[0])
        if abs(dx * (slopes[1] - slopes[0])) < .027 * height:
            continue
        triangle = np.array([point, [x + dx, y + dx * slopes[0]], [x + dx, y + dx * slopes[1]]])
        # Measure a narrower tip inside the visible top against the patch below it.
        xs = np.linspace(x + .52 * dx, x + .90 * dx, 8)
        ys = y + (xs - x) * sum(slopes) / 2
        center = np.column_stack((xs, ys))
        lower_edge = np.maximum(y + (xs - x) * slopes[0], y + (xs - x) * slopes[1])
        below = np.column_stack((xs, lower_edge + .025 * height))
        contrast = float(np.median(sample_pixels(gray, center) - sample_pixels(gray, below)))
        if contrast < 10:
            continue
        score = .59 + min(.15, contrast / 120) + .09 * confidence
        candidates.append(("table", triangle, score, indices, "partial-tabletop-edges"))
    ranked = sorted(candidates, key=lambda row: -row[2])
    return combine_tabletop_tips(ranked, width)


def combine_tabletop_tips(ranked, width):
    """Combine two measured tips only when they close the same tabletop."""
    for first, second in combinations(ranked, 2):
        a, b = sorted((first, second), key=lambda row: row[1][0, 0])
        left, right = a[1], b[1]
        if not (left[0, 0] < left[1, 0] < right[0, 0] and left[0, 0] < right[1, 0] < right[0, 0]):
            continue
        if abs(left[1, 0] - right[1, 0]) > .025 * width:
            continue
        left_y, right_y = np.sort(left[1:, 1]), np.sort(right[1:, 1])
        shared = min(left_y[1], right_y[1]) - max(left_y[0], right_y[0])
        if shared < .75 * min(float(np.ptp(left_y)), float(np.ptp(right_y))):
            continue
        axis_x = (left[1, 0] + right[1, 0]) / 2
        top, bottom = (left_y + right_y) / 2
        outline = np.array([left[0], [axis_x, top], right[0], [axis_x, bottom]])
        return [("table", outline, max(a[2], b[2]), sorted(set(a[3] + b[3])), "closed-tabletop-edges")]
    return ranked[:2]


def wall_candidate(raster, gray, lines, has_window, corners):
    """Use a broad trim edge with a smooth, materially distinct facade above it."""
    height, width = gray.shape
    for index, line in enumerate(lines):
        a, b = sorted(line, key=lambda point: point[0])
        dx, dy = b - a
        if dx < .21 * width or abs(dy) > .18 * dx or not .34 * height < (a[1] + b[1]) / 2 < .84 * height:
            continue
        near = np.linspace(a, b, 19)[1:-1]
        upper = near - [0, .115 * height]
        lower = near + [0, .10 * height]
        wall = sample_pixels(raster, upper)
        below = sample_pixels(raster, lower)
        contrast = np.linalg.norm(np.median(wall, axis=0) - np.median(below, axis=0))
        uniform = np.mean(np.linalg.norm(wall - np.median(wall, axis=0), axis=1) < 44)
        warmth = np.median(wall[:, 2] - wall[:, 0])
        if contrast < (25 if has_window else 42) or uniform < .67:
            continue
        if not has_window and not 13 <= warmth <= 65:
            continue
        polygon = np.array([upper[0], upper[-1], b, a])
        for point, indices, confidence in corners:
            if index not in indices or confidence < .65:
                continue
            other = next(other for other in indices if other != index)
            direction = lines[other, 1] - lines[other, 0]
            if abs(direction[0]) <= .30 * abs(direction[1]) and lines[other, :, 1].min() < point[1] - .07 * height:
                return ("wall", polygon, .64 + min(.16, contrast / 220), [index, other], "trim-and-wall-junction")
        return ("wall", polygon, .60 + min(.16, contrast / 220), [index], "long-trim-and-uniform-surface")
    return None


def detect_surfaces(raster, gray, lines, corners, *, structural, face_bounds=()):
    """Return a few scored candidates, each describing only the visible patch."""
    diagonal = float(np.hypot(*gray.shape))
    windows = window_candidates(raster, gray, lines, structural=structural, face_bounds=face_bounds)
    candidates = windows + tabletop_candidates(gray, lines, corners)
    if wall := wall_candidate(raster, gray, lines, bool(windows), corners if structural else ()):
        candidates.append(wall)
    road = find_road(raster, gray, diagonal)
    if road:
        candidates.append(road)
    if structural:
        fence = fence_candidate(lines, *gray.shape)
        if fence is None and road and road[4] == "paired-ruts-trend":
            fence = roadside_boundary(raster, road[1])
        if fence:
            candidates.append(fence)
    return candidates
