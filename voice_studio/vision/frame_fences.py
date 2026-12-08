"""Identify measured boundaries of rail fences and rough roadside enclosures."""

from itertools import combinations

import cv2
import numpy as np


def fence_candidate(lines, height, width):
    """Find an enclosure-like span with two rails and at least three measured uprights."""
    sides = lines[:, 1] - lines[:, 0]
    rails = np.flatnonzero((np.abs(sides[:, 0]) >= .16 * width)
                           & (np.abs(sides[:, 1]) <= .58 * np.abs(sides[:, 0])))
    posts = np.flatnonzero((np.abs(sides[:, 1]) >= .045 * height)
                           & (np.abs(sides[:, 0]) <= .22 * np.abs(sides[:, 1])))
    best = None
    for first, second in combinations(rails[:14], 2):
        top, bottom = sorted((first, second), key=lambda index: lines[index, :, 1].mean())
        upper, lower = [segment[np.argsort(segment[:, 0])] for segment in lines[[top, bottom]]]
        left, right = max(upper[0, 0], lower[0, 0]), min(upper[1, 0], lower[1, 0])
        if right - left < .19 * width:
            continue
        x = np.array([left, right])
        top_y = np.interp(x, upper[:, 0], upper[:, 1])
        bottom_y = np.interp(x, lower[:, 0], lower[:, 1])
        if min(bottom_y - top_y) < .045 * height or max(bottom_y - top_y) > .28 * height:
            continue
        if (bottom_y + top_y).mean() / 2 < .43 * height:
            continue
        observed = fence_posts(lines, posts, x, top_y, bottom_y, height)
        if len(observed) < 3:
            continue
        positions = np.array([position for position, _ in observed])
        gaps = np.diff(positions)
        if np.ptp(positions) < .55 * (right - left) or gaps.max() > 2.5 * gaps.min():
            continue
        score = .59 + min(.21, .035 * len(observed)) + .10 * (right - left) / width
        polygon = np.column_stack(([left, right, right, left], [*top_y, *bottom_y[::-1]]))
        if best is None or score > best[2]:
            best = ("fence", polygon, score, [int(top), int(bottom), *(i for _, i in observed)],
                    "rails-and-repeated-uprights")
    return best


def fence_posts(lines, posts, span, top, bottom, height):
    """Keep distinct posts whose ends reach both visible rails."""
    matches = []
    for index in posts:
        segment = lines[index]
        x = float(segment[:, 0].mean())
        if not span[0] < x < span[1]:
            continue
        expected = np.array([np.interp(x, span, top), np.interp(x, span, bottom)])
        if np.max(np.abs(np.sort(segment[:, 1]) - expected)) <= .034 * height:
            matches.append((x, int(index)))
    distinct = []
    for x, index in sorted(matches):
        if not distinct or x - distinct[-1][0] >= .045 * (span[1] - span[0]):
            distinct.append((x, index))
    return distinct


def masonry_section(lab, x, ground):
    """Measure the junction of a rough, low-chroma vertical surface with grass below."""
    height, width = lab.shape[:2]
    strip = max(2, round(width * .014))
    column = lab[:, x - strip:x + strip]
    light, warmth = np.median(column, axis=1)[:, [0, 2]].T
    relief = np.percentile(column[:, :, 0], 80, axis=1) - np.percentile(column[:, :, 0], 20, axis=1)
    smoothed = cv2.blur(np.float32(warmth[:, None]), (1, 7))[:, 0]
    window = max(6, round(.045 * height))
    for base in range(round(.90 * height), round(.52 * height), -2):
        outside = float(np.median(smoothed[base:base + window]))
        inside = float(np.median(smoothed[base - window:base]))
        if outside < ground - 3 or outside - inside < 5:
            continue
        best_top = None
        best_contrast = 7.
        for top in range(base - 2 * window, round(.41 * height), -2):
            if np.mean(smoothed[top:base] >= outside - 3) > .21:
                break
            contrast = np.mean(light[top - window:top]) - np.mean(light[top:top + window])
            if contrast > best_contrast and np.median(relief[top:base]) >= 13:
                best_top, best_contrast = top, contrast
        if best_top is not None:
            return x, best_top, base
    return None


def roadside_boundary(raster, road):
    """Fit a bounded roadside strip from repeated, adjacent masonry-to-grass observations."""
    height, width = raster.shape[:2]
    if width < 1.25 * height:
        return None
    lab = cv2.cvtColor(raster, cv2.COLOR_BGR2Lab)
    ground = np.median(lab[round(.91 * height):, :, 2])
    if ground < 133:
        return None
    left, right = road[:, 0].min(), road[:, 0].max()
    strips = [(round(.035 * width), round(left - .03 * width)),
              (round(right + .03 * width), round(.965 * width))]
    best = None
    for start, end in strips:
        if end - start < .25 * width:
            continue
        points = [masonry_section(lab, x, ground) for x in np.linspace(start, end, 10).astype(int)]
        for index in range(len(points) - 4):
            span = points[index:index + 5]
            if any(point is None for point in span):
                continue
            x, top, bottom = np.asarray(span).T
            upper, lower = [np.polyval(np.polyfit(x, values, 1), x) for values in (top, bottom)]
            error = max(np.max(np.abs(top - upper)), np.max(np.abs(bottom - lower)))
            if error > .045 * height or np.min(lower - upper) < .075 * height:
                continue
            corners = np.array([[x[0], upper[0]], [x[-1], upper[-1]],
                                [x[-1], lower[-1]], [x[0], lower[0]]])
            score = .70 - .40 * error / height
            if best is None or score > best[2]:
                best = ("fence", corners, score, [], "rough-boundary-beside-road")
    return best
