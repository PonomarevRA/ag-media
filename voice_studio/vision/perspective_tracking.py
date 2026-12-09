"""Corroborate measured geometry in two samples of the same shot."""

from math import atan2, cos, degrees, radians, sin

import cv2
import numpy as np

MIN_AXIS_ALIGNMENT = cos(radians(6))


def edge_pixels(sample, size):
    """Convert the report's ordered edge endpoints to a pixel array."""
    return np.array([[[row["x1"], row["y1"]], [row["x2"], row["y2"]]]
                     for row in sample["edges"]], dtype=float).reshape(-1, 2, 2) * size


def edge_matches(first, second, tolerance):
    """Count one-to-one observed overlaps above a shared-angle and offset threshold."""
    used = set()
    for a, b in first:
        length = np.linalg.norm(b - a)
        if length <= 0:
            continue
        direction = (b - a) / length
        normal = np.array([-direction[1], direction[0]])
        best = None
        for index, candidate in enumerate(second):
            if index in used:
                continue
            delta = candidate - a
            axis = candidate[1] - candidate[0]
            candidate_length = np.linalg.norm(axis)
            if abs(axis @ direction) < MIN_AXIS_ALIGNMENT * candidate_length or candidate_length <= 0:
                continue
            distances = np.abs(delta @ normal)
            if distances.mean() > tolerance or abs(distances[1] - distances[0]) > tolerance * 2:
                continue
            projected = delta @ direction
            overlap = min(length, projected.max()) - max(0., projected.min())
            if overlap < .48 * min(length, candidate_length):
                continue
            if best is None or distances.mean() < best[0]:
                best = (float(distances.mean()), index)
        if best is not None:
            used.add(best[1])
    return len(used)


def corroborate_families(previous, current, motion, shape, before):
    """Match measured edge spans after a verified background transform."""
    if motion.get("status") != "ok" or motion["confidence"] < .62:
        return
    prior = previous.get("perspectiveFamilies", ())
    families = current.get("perspectiveFamilies", ())
    if not prior or not families:
        return
    size = np.array([shape[1], shape[0]])
    origin = size / 2
    theta = radians(motion["rollDeg"])
    rotate = np.array([[cos(theta), -sin(theta)], [sin(theta), cos(theta)]]) * motion["scale"]
    shift = np.array([motion["shiftX"], motion["shiftY"]]) * size
    earlier_edges = (edge_pixels(previous, size) - origin) @ rotate.T + origin + shift
    current_edges = edge_pixels(current, size)
    for family in families:
        visible = current_edges[family["edgeIndices"]]
        count = max(edge_matches(earlier_edges[item["edgeIndices"]], visible, .015 * np.linalg.norm(size))
                    for item in prior)
        if count >= 2:
            family["confirmation"] = {"basis": "same-shot-edges", "fromMs": before, "support": count}


def convex_overlap(first, second):
    """Return overlap of the convex envelopes relative to the smaller one."""
    first = cv2.convexHull(first) if not cv2.isContourConvex(first) else first
    second = cv2.convexHull(second) if not cv2.isContourConvex(second) else second
    minimum = min(cv2.contourArea(first), cv2.contourArea(second))
    if minimum <= 0:
        return 0.
    common, _ = cv2.intersectConvexConvex(first, second)
    return common / minimum


def raster_pair(first, second, first_mask, second_mask):
    """Resize both views once and keep foreground masks in the same pixel space."""
    height, width = second.shape[:2]
    scale = min(1., 640 / max(height, width))
    size = (round(width * scale), round(height * scale))
    views, excluded = [], []
    for image, mask in ((first, first_mask), (second, second_mask)):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        views.append(cv2.resize(gray, size, interpolation=cv2.INTER_AREA))
        excluded.append(None if mask is None else cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST))
    return views, excluded, np.array(size, dtype=np.float32)


def local_tracks(views, masks, source):
    """Track corners inside the earlier patch and discard poor reciprocal matches."""
    first, second = views
    allowed = np.zeros(first.shape, np.uint8)
    cv2.fillPoly(allowed, [np.rint(source).astype(np.int32)], 255)
    if masks[0] is not None:
        allowed[masks[0] != 0] = 0
    features = cv2.goodFeaturesToTrack(first, 48, .012, 5, mask=allowed)
    if features is None or len(features) < 8:
        return None
    options = {"winSize": (21, 21), "maxLevel": 3}
    target, forward, _ = cv2.calcOpticalFlowPyrLK(first, second, features, None, **options)
    if target is None or forward is None:
        return None
    backward, valid, _ = cv2.calcOpticalFlowPyrLK(second, first, target, None, **options)
    if backward is None or valid is None:
        return None
    origin, moved = features.reshape(-1, 2), target.reshape(-1, 2)
    error = np.linalg.norm(backward.reshape(-1, 2) - origin, axis=1)
    x, y = moved.T
    inside = (x >= 0) & (x < second.shape[1]) & (y >= 0) & (y < second.shape[0])
    keep = (forward.ravel() != 0) & (valid.ravel() != 0) & (error <= 1.25) & inside
    if masks[1] is not None:
        px, py = moved[keep].astype(int).T
        keep[keep] = masks[1][py, px] == 0
    return origin[keep], moved[keep]


def verified_plane(views, masks, source, target):
    """Require distributed inliers and independently observed overlapping polygons."""
    if convex_overlap(source, target) < .24:
        return None
    tracks = local_tracks(views, masks, source)
    if tracks is None or len(tracks[0]) < 8:
        return None
    origin, moved = tracks
    model, mask = cv2.findHomography(origin, moved, getattr(cv2, "USAC_MAGSAC", cv2.RANSAC), 2.0)
    if model is None or mask is None or not np.isfinite(model).all():
        return None
    inliers = mask.ravel().astype(bool)
    count = int(inliers.sum())
    if count < 7 or count / len(origin) < .72:
        return None
    if cv2.contourArea(cv2.convexHull(origin[inliers])) < max(30, .08 * cv2.contourArea(source)):
        return None
    warped = cv2.perspectiveTransform(source[None], model)[0]
    if not np.isfinite(warped).all():
        return None
    if cv2.isContourConvex(source) and not cv2.isContourConvex(warped):
        return None
    area_ratio = cv2.contourArea(warped) / cv2.contourArea(source)
    if not .58 <= area_ratio <= 1.72 or convex_overlap(warped, target) < .58:
        return None
    predicted = cv2.perspectiveTransform(origin[inliers][None], model)[0]
    error = float(np.median(np.linalg.norm(predicted - moved[inliers], axis=1)))
    return (count, round(error, 3), model) if error <= 1.5 else None


def confirmed_road_angle(previous, current, transform, work_size, source_size):
    """Blend two road directions when local registration agrees with the current measurement."""
    if not previous.get("axis") or "angleDeg" not in current:
        return None
    origin = np.asarray(previous["axis"], dtype=np.float32) * work_size
    warped = cv2.perspectiveTransform(origin[None], transform)[0]
    dx, dy = (warped[1] - warped[0]) * (source_size / work_size)
    if not np.isfinite([dx, dy]).all() or np.hypot(dx, dy) < 3:
        return None
    angle = current["angleDeg"]
    offset = (degrees(atan2(dy, dx)) - angle + 180) % 360 - 180
    if abs(offset) <= 12:
        return round(angle + offset / 2, 1)
    return None


def corroborate_surfaces(first, second, previous, current, first_mask, second_mask, before):
    """Attach same-shot registration evidence without extending a measured surface."""
    prior = previous.get("surfaces", ())
    surfaces = current.get("surfaces", ())
    if not prior or not surfaces:
        return
    views, excluded, size = raster_pair(first, second, first_mask, second_mask)
    for surface in surfaces:
        target = np.array(surface["polygon"], dtype=np.float32) * size
        for item in prior:
            if item["kind"] != surface["kind"] or item.get("side") != surface.get("side"):
                continue
            source = np.array(item["polygon"], dtype=np.float32) * size
            try:
                fit = verified_plane(views, excluded, source, target)
            except (ValueError, cv2.error):
                continue
            if fit is not None:
                count, error, transform = fit
                evidence = {"basis": "same-shot-plane", "fromMs": before, "support": count,
                            "reprojectionPx": error}
                if surface["kind"] == "road":
                    # Convert the local fit back from the working raster to normalized source coordinates.
                    to_work = np.diag([*size, 1.])
                    surface["localTransform"] = (np.diag([*(1 / size), 1.]) @ transform @ to_work).tolist()
                    angle = confirmed_road_angle(item, surface, transform, size, np.array(second.shape[1::-1]))
                    if angle is not None:
                        evidence["angleDeg"] = angle
                surface["confirmation"] = evidence
                break
