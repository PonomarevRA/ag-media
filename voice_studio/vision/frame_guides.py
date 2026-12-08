"""Decide whether nearby measured fragments support one guide across a gap."""

from math import cos, radians

import numpy as np

from voice_studio.vision.frame_trend import confirmed_prefix

MIN_ALIGNMENT = cos(radians(5))


def sample_pixels(image, points):
    """Sample a bounded raster at pixel coordinates, including near its edges."""
    height, width = image.shape[:2]
    x, y = np.rint(points).astype(int).T
    return image[y.clip(0, height - 1), x.clip(0, width - 1)].astype(float)


def side_colors(image, points, normal, offset):
    """Measure both sides of an edge while avoiding the blurred center pixel."""
    return np.stack([sample_pixels(image, points - normal * offset),
                     sample_pixels(image, points + normal * offset)], axis=1)


def gap_evidence(image, start, end, direction, diagonal):
    """Require compatible material on both sides and measure the edge inside the gap."""
    normal = np.array([-direction[1], direction[0]])
    offset = max(3., .006 * diagonal)
    steps = np.linspace(4, max(5, .014 * diagonal), 5)[:, None] * direction
    prior = np.median(side_colors(image, start - steps, normal, offset), axis=0)
    following = np.median(side_colors(image, end + steps, normal, offset), axis=0)
    contrast = following[1] - following[0]
    if min(np.linalg.norm(contrast), np.linalg.norm(prior[1] - prior[0])) < 18:
        return None
    if np.max(np.linalg.norm(following - prior, axis=1)) > 32 or contrast @ (prior[1] - prior[0]) <= 0:
        return None
    samples = side_colors(image, np.linspace(start, end, 11)[1:-1], normal, offset)
    delta = samples[:, 1] - samples[:, 0]
    aligned = delta @ contrast >= .35 * (contrast @ contrast)
    support = float(np.mean(aligned))
    changed = np.max(np.linalg.norm(samples - (prior + following) / 2, axis=2), axis=1)
    # Bands act like price intervals: isolated loss of support can recover within the same trend.
    bars = [True, *(part.any() for part in np.split(aligned, 3)), True]
    confirmed, _ = confirmed_prefix(bars)
    if confirmed != len(bars):
        return None
    if support >= .65 and np.median(changed) <= 35:
        return "measured-across-gap", support
    # A short loss of contrast can hide an edge. A material jump or long blind span ends the guide.
    length = float(np.linalg.norm(end - start))
    if length <= .036 * diagonal and support >= .15 and np.max(changed) <= 30:
        return "short-low-contrast-gap", support
    return None


def junction_blocks(start, end, direction, corners, diagonal):
    """Stop at a measured corner rather than joining a different collinear structure."""
    distance = float(np.dot(end - start, direction))
    for point, _, confidence in corners:
        if confidence < .62:
            continue
        offset = point - start
        projection = float(np.dot(offset, direction))
        if -.009 * diagonal <= projection <= distance + .009 * diagonal:
            if np.linalg.norm(offset - projection * direction) <= .009 * diagonal:
                return True
    return False


def guide_links(image, lines, lengths, corners):
    """Return short gap links between visible edge endpoints, without extrapolation."""
    diagonal = float(np.hypot(*image.shape[:2]))
    directions = (lines[:, 1] - lines[:, 0]) / lengths[:, None]
    accepted = []
    for first, line in enumerate(lines):
        direction = directions[first]
        for second in range(first + 1, len(lines)):
            if abs(directions[second] @ direction) < MIN_ALIGNMENT:
                continue
            other = lines[second]
            delta = (other - line[0]) @ direction
            if delta.min() > lengths[first]:
                start, end, axis = line[1], other[delta.argmin()], direction
            elif delta.max() < 0:
                start, end, axis = line[0], other[delta.argmax()], -direction
            else:
                continue
            gap = end - start
            distance = float(gap @ axis)
            if not .003 * diagonal <= distance <= .075 * diagonal:
                continue
            if np.linalg.norm(gap - distance * axis) > max(2., .006 * diagonal):
                continue
            if junction_blocks(start, end, axis, corners, diagonal):
                continue
            if evidence := gap_evidence(image, start, end, axis, diagonal):
                reason, support = evidence
                accepted.append((distance, first, second, start, end, reason, support))
    linked_endpoints = set()
    output = []
    for _, first, second, start, end, reason, support in sorted(accepted, key=lambda row: row[:3]):
        ends = {(first, tuple(start)), (second, tuple(end))}
        if ends & linked_endpoints:
            continue
        linked_endpoints.update(ends)
        output.append((start, end, [first, second], reason, support))
        if len(output) == 12:
            break
    return output
