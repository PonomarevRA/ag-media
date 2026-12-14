"""Report straight edges, visible junctions, supported perspective and repeated motifs."""

import cv2
import numpy as np

from voice_studio.vision.frame_contrast import measure_contrast_grid
from voice_studio.vision.frame_rhythm import find_rhythms
from voice_studio.vision.frame_guides import guide_links
from voice_studio.vision.frame_landscape_grid import enrich_outdoor_surfaces
from voice_studio.vision.frame_surfaces import detect_surfaces
from voice_studio.vision.frame_texture import measured_trends, orientation_field
from voice_studio.vision.frame_texture_grid import measure_texture_grid
from voice_studio.vision.projective_families import fit_families, serialize_family
from voice_studio.vision.spatial_color import color_grid_enabled


MAX_GEOMETRY_SIZE = 720
MAX_EDGES = 64
MAX_EDGE_CANDIDATES = 3 * MAX_EDGES
MAX_CORNERS = 10
MAX_VANISHING_POINTS = 2
MIN_FRAME_SIDE = 48
ANGULAR_TOLERANCE = np.sin(np.deg2rad(1.2))
NEAR_PARALLEL = np.cos(np.deg2rad(3))


def content_bounds(frame):
    """Ignore near-black matte rows or columns when there is visible image elsewhere."""
    height, width = frame.shape[:2]
    # Invert the all-channel matte test once. Retain the exact 8% row and column rule.
    dark = cv2.inRange(frame, (0, 0, 0), (18, 18, 18))
    rows = np.flatnonzero((width - np.count_nonzero(dark, axis=1)) / width >= .08)
    columns = np.flatnonzero((height - np.count_nonzero(dark, axis=0)) / height >= .08)
    if not len(rows) or not len(columns):
        return 0, 0, width, height
    x, y = int(columns[0]), int(rows[0])
    right, bottom = int(columns[-1]) + 1, int(rows[-1]) + 1
    if (max(x, width - right) > .23 * width or max(y, height - bottom) > .23 * height
            or right - x < MIN_FRAME_SIDE or bottom - y < MIN_FRAME_SIDE):
        return 0, 0, width, height
    return x, y, right, bottom


def working_raster(frame):
    """Return the bounded content raster and a map from it to the source pixels."""
    height, width = frame.shape[:2]
    scale = min(1., MAX_GEOMETRY_SIZE / max(height, width))
    work_width, work_height = max(1, round(width * scale)), max(1, round(height * scale))
    raster = frame
    if scale < 1.:
        raster = cv2.resize(frame, (work_width, work_height), interpolation=cv2.INTER_AREA)
    x, y, right, bottom = content_bounds(raster)
    return raster[y:bottom, x:right], np.array([x, y]), np.array([width / work_width, height / work_height])


def straight_edges(gray):
    """Keep the strongest long image segments, omitting lines on the matte boundary."""
    raw = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    if raw is None:
        return np.empty((0, 2, 2)), np.empty(0)
    segments = raw.reshape(-1, 2, 2)
    length = np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1)
    height, width = gray.shape
    x, y = segments[:, :, 0], segments[:, :, 1]
    border = ((x < 4).all(axis=1) | (x > width - 4).all(axis=1)
              | (y < 4).all(axis=1) | (y > height - 4).all(axis=1))
    diagonal = np.hypot(width, height)
    kept = np.flatnonzero((length >= .052 * diagonal) & ~border)
    order = kept[np.argsort(-length[kept], kind="stable")[:MAX_EDGE_CANDIDATES]]
    selected = deduplicate_edges(segments[order], length[order], max(5.5, .009 * diagonal))
    return segments[order[selected]], length[order[selected]]


def line_vectors(lines, lengths):
    """Return unit directions, midpoints, normals and homogeneous line equations."""
    directions = (lines[:, 1] - lines[:, 0]) / lengths[:, None]
    midpoints = lines.mean(axis=1)
    normals = np.column_stack((-directions[:, 1], directions[:, 0]))
    equations = np.column_stack((normals, -(normals * midpoints).sum(axis=1)))
    return directions, midpoints, normals, equations


def deduplicate_edges(lines, lengths, tolerance):
    """Keep the longest representative when nearby contours overlap along the same edge."""
    directions, midpoints, normals, _ = line_vectors(lines, lengths)
    kept = []
    for index, (segment, direction) in enumerate(zip(lines, directions, strict=True)):
        parallel = np.abs(directions[kept] @ direction) >= NEAR_PARALLEL
        offsets = np.abs((midpoints[kept] - midpoints[index]) @ normals[index])
        neighbors = np.array(kept, dtype=int)[parallel & (offsets <= tolerance)]
        projected = (lines[neighbors] - segment[0]) @ direction
        overlap = np.minimum(projected.max(axis=1), lengths[index]) - np.maximum(projected.min(axis=1), 0)
        if np.any(overlap >= .55 * np.minimum(lengths[neighbors], lengths[index])):
            continue
        kept.append(index)
        if len(kept) == MAX_EDGES:
            break
    return np.array(kept, dtype=int)


def line_intersections(equations, minimum_angle):
    """Find reliably nonparallel line-pair intersections and return generating indices."""
    left, right = np.triu_indices(len(equations), k=1)
    crosses = np.cross(equations[left], equations[right])
    valid = np.abs(crosses[:, 2]) > np.sin(np.deg2rad(minimum_angle))
    intersections = crosses[valid]
    return intersections[:, :2] / intersections[:, 2:], np.column_stack((left[valid], right[valid]))


def passes_through_corner(point, edge_index, lines, directions, diagonal):
    """Check for a collinear continuation on the other side of the candidate junction."""
    arm = lines[edge_index] - point
    direction = directions[edge_index]
    if arm.mean(axis=0) @ direction < 0:
        direction = -direction
    along = (lines - point) @ direction
    normals = np.array([-direction[1], direction[0]])
    across = np.abs((lines - point) @ normals).max(axis=1)
    aligned = np.abs(directions @ direction) >= NEAR_PARALLEL
    starts_near = along.max(axis=1) >= -.045 * diagonal
    extends_beyond = along.min(axis=1) < -.045 * diagonal
    return np.any(aligned & (across <= max(6., .011 * diagonal)) & starts_near & extends_beyond)


def visible_corners(lines, lengths, height, width):
    """Find corners where differently oriented, substantial edge endpoints almost touch."""
    directions, _, _, equations = line_vectors(lines, lengths)
    points, pairs = line_intersections(equations, 12)
    diagonal = np.hypot(width, height)
    inside = ((points >= 4) & (points < np.array([width, height]) - 4)).all(axis=1)
    points, pairs = points[inside], pairs[inside]
    endpoint_distance = np.linalg.norm(lines[pairs] - points[:, None, None, :], axis=-1).min(axis=-1)
    pair_lengths = lengths[pairs]
    limits = np.minimum(.018 * diagonal, .23 * pair_lengths)
    close = (endpoint_distance <= limits).all(axis=1)
    relative_gap = (endpoint_distance[close] / limits[close]).mean(axis=1)
    arm_strength = np.minimum(1., pair_lengths[close].min(axis=1) / (.13 * diagonal))
    scores = .56 + .35 * arm_strength - .20 * relative_gap
    selected = []
    points, pairs = points[close], pairs[close]
    for index in np.argsort(-scores, kind="stable"):
        point = points[index]
        if any(np.linalg.norm(point - previous[0]) < .025 * diagonal for previous in selected):
            continue
        pair = pairs[index]
        # Line detection often splits crossing strokes into halves. Two continuations reveal a crossing.
        if all(passes_through_corner(point, edge_index, lines, directions, diagonal) for edge_index in pair):
            continue
        selected.append((point, pair.tolist(), float(scores[index])))
        if len(selected) == MAX_CORNERS:
            break
    return selected


def candidate_intersections(equations, width, height):
    """Constrain vanishing-point candidates to the visible area and the near field outside it."""
    points, _ = line_intersections(equations, 5)
    center = np.array([width, height]) / 2
    return points[(np.abs(points - center) <= 1.55 * np.array([width, height])).all(axis=1)]


def distinct_support(indices, normals, directions, midpoints, tolerance):
    """Count nearby parallel responses from the same physical edge only once."""
    kept = []
    for index in indices:
        n = normals[index]
        d = directions[index]
        if all(abs(np.dot(n, midpoints[other] - midpoints[index])) > tolerance
               or abs(np.dot(d, directions[other])) < NEAR_PARALLEL for other in kept):
            kept.append(int(index))
    return kept


def vanishing_points(lines, lengths, height, width):
    """Require separated, spatially distributed edges to support a vanishing point."""
    if len(lines) < 4:
        return []
    diagonal = float(np.hypot(width, height))
    directions, midpoints, normals, equations = line_vectors(lines, lengths)
    candidates = candidate_intersections(equations, width, height)
    if not len(candidates):
        return []
    separation = candidates[:, None, :] - midpoints
    distance = np.linalg.norm(separation, axis=2)
    residual = np.abs((separation * normals).sum(axis=2))
    # A perspective ray can end near the vanishing point but must not cross it through its interior.
    along = np.abs((separation * directions).sum(axis=2))
    extends_to_point = along >= lengths / 2 - .014 * diagonal
    inliers = ((distance >= .085 * diagonal) & extends_to_point
               & (residual <= np.maximum(2., distance * ANGULAR_TOLERANCE)))
    scores = (inliers * np.minimum(lengths, .16 * diagonal)).sum(axis=1)
    hypotheses = []
    # Recheck distinct support for the strongest hypotheses; the initial vote can count both sides of a trim.
    for index in np.argsort(-scores, kind="stable")[:64]:
        support = distinct_support(np.flatnonzero(inliers[index]), normals, directions, midpoints, .014 * diagonal)
        if len(support) < 4:
            continue
        if np.linalg.norm(np.ptp(midpoints[support], axis=0)) < .24 * diagonal:
            continue
        directions_agree = np.abs(directions[support] @ directions[support].T)
        if directions_agree.min() > np.cos(np.deg2rad(5)):
            continue
        score = float(np.minimum(lengths[support], .16 * diagonal).sum())
        dispersion = float(np.median(residual[index, support] / distance[index, support]))
        confidence = min(.99, (.58 + .045 * min(7, len(support))) * (1 - 12 * dispersion))
        hypotheses.append((score, candidates[index], support, confidence))
    selected = []
    for item in sorted(hypotheses, key=lambda row: -row[0]):
        _, point, support, _ = item
        if any(np.linalg.norm(point - previous[1]) < .12 * width
               or len(set(support) & set(previous[2])) >= .5 * min(len(support), len(previous[2]))
               for previous in selected):
            continue
        selected.append(item)
        if len(selected) == MAX_VANISHING_POINTS:
            break
    return selected


def normalized_points(points, origin, pixel_scale, frame_size):
    """Transform content-raster positions into source-relative coordinates."""
    return ((np.asarray(points) + origin) * pixel_scale) / frame_size


def source_angle(delta, pixel_scale):
    """Express a screen direction in original pixels, with positive y downward."""
    x, y = delta * pixel_scale
    return round(float(np.degrees(np.arctan2(y, x))), 1)


def reported_surface(surface, origin, pixel_scale, frame_size, lines, families):
    """Serialize a visible patch and, for a road, its observed near-to-far axis."""
    kind, polygon, confidence, indices, basis = surface[:5]
    coordinates = normalized_points(polygon, origin, pixel_scale, frame_size).clip(0, 1)
    report = {"kind": kind, "basis": basis, "edgeIndices": indices, "confidence": round(float(confidence), 3),
              "polygon": np.round(coordinates, 5).tolist()}
    if basis == "paired-ruts-lab-grid":
        report.update(basis="paired-ruts-trend", materialRefinement="lab-grid")
    if basis in {"lab-grid-masonry-left", "lab-grid-masonry-right"}:
        report.update(basis="lab-grid-masonry-contour", side=basis.rsplit("-", 1)[-1])
    if kind in {"road", "fence"}:
        first, last = surface_axis(kind, polygon)
        axis = normalized_points([first, last], origin, pixel_scale, frame_size).clip(0, 1)
        report.update(axis=np.round(axis, 5).tolist(), angleDeg=source_angle(last - first, pixel_scale))
    if indices and families:
        family_indices = [index for index, family in enumerate(families) if set(indices) & set(family["edgeIndices"])]
        if family_indices:
            report["familyIndices"] = family_indices
    if indices:
        local_angles = []
        for index in indices:
            a, b = lines[index]
            angle = round((source_angle(b - a, pixel_scale) + 90) % 180 - 90, 1)
            if all(abs((angle - prior + 90) % 180 - 90) > 6 for prior in local_angles):
                local_angles.append(angle)
        report["edgeAnglesDeg"] = local_angles
    return report


def surface_axis(kind, polygon):
    """Use near and far road ends, or local midpoints at the ends of a fence."""
    if kind == "road":
        return polygon[2:].mean(axis=0), polygon[:2].mean(axis=0)
    if len(polygon) == 4:
        return polygon[[0, 3]].mean(axis=0), polygon[[1, 2]].mean(axis=0)
    x = polygon[:, 0]
    margin = .12 * np.ptp(x)
    return polygon[x <= x.min() + margin].mean(axis=0), polygon[x >= x.max() - margin].mean(axis=0)


def reported_direction(points, offset, support, origin, scale, size):
    """Store the observed interval and its local direction in original image coordinates."""
    delta = points[1] - points[0]
    heading = np.arctan2(delta[1], delta[0]) + offset
    angle = source_angle(np.array([np.cos(heading), np.sin(heading)]), scale)
    return {"points": np.round(normalized_points(points, origin, scale, size), 5).tolist(),
            "angleDeg": angle, "support": support, "basis": "gabor-texture"}


def shared_vertical(families, lines, width):
    """Mark a vertical direction only when steep supports span separate image regions."""
    for family in families:
        edges = lines[family["edgeIndices"]]
        axes = np.abs(edges[:, 1] - edges[:, 0])
        if (np.mean(axes[:, 0] < .22 * axes[:, 1]) >= .85
                and np.ptp(edges[:, :, 0].mean(axis=1)) >= .30 * width):
            family["role"] = "scene-vertical"
            break


def frame_perspective(lines, lengths, raster, origin, scale, size, mode):
    """Return the full projective evidence and near-field points for existing callers."""
    height, width = raster.shape[:2]
    if mode == "legacy":
        points = []
        for _, point, indices, confidence in vanishing_points(lines, lengths, height, width):
            x, y = normalized_points(point, origin, scale, size)
            points.append({"x": float(x), "y": float(y), "support": len(indices),
                           "confidence": round(confidence, 3), "edgeIndices": indices})
        return [], points
    center = np.array([width, height]) / 2
    diagonal = np.hypot(width, height)
    families = [serialize_family(fit, center, diagonal, origin, scale, size)
                for fit in fit_families(lines, lengths, height, width)]
    shared_vertical(families, lines, width)
    points = [row for row in families if row["kind"] == "finite"
              and -.9 <= row["x"] <= 1.9 and -.9 <= row["y"] <= 1.9]
    return families, points[:MAX_VANISHING_POINTS]


def analyze_frame_geometry(frame, *, geometry=True, rhythm=False, perspective="tracked",
                           texture_scratch=None, contrast_scratch=None, texture_grid=True,
                           texture_grid_scratch=None, decoded_pixel_scale=(1., 1.), faces=()):
    """Analyze a BGR uint8 raster, returning compact source-relative geometry when enabled."""
    result = {"edges": [], "corners": [], "vanishingPoints": [], "rhythms": []}
    if not (geometry or rhythm) or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        return result
    height, width = frame.shape[:2]
    if min(height, width) < MIN_FRAME_SIDE:
        return result
    raster, origin, pixel_scale = working_raster(frame)
    local_height, local_width = raster.shape[:2]
    if min(local_height, local_width) < MIN_FRAME_SIDE:
        return result
    frame_size = np.array([width, height])
    if geometry:
        gray = cv2.cvtColor(raster, cv2.COLOR_BGR2GRAY)
        top_left, bottom_right = normalized_points(
            [[0, 0], [local_width, local_height]], origin, pixel_scale, frame_size).clip(0, 1)
        contrast_bounds = np.round([*top_left, *(bottom_right - top_left)], 6).tolist()
        result["contrastGrid"] = measure_contrast_grid(gray, contrast_bounds, bgr=raster, scratch=contrast_scratch)
        if texture_grid:
            result["textureGrid"] = measure_texture_grid(
                gray, contrast_bounds, scratch=texture_grid_scratch, pixel_scale=pixel_scale * decoded_pixel_scale)
        lines, lengths = straight_edges(gray)
        for first, second in normalized_points(lines, origin, pixel_scale, frame_size).clip(0, 1):
            x1, y1 = map(float, first)
            x2, y2 = map(float, second)
            result["edges"].append({"x1": x1, "y1": y1, "x2": x2, "y2": y2})
        corners = visible_corners(lines, lengths, local_height, local_width)
        for point, indices, confidence in corners:
            x, y = normalized_points(point, origin, pixel_scale, frame_size)
            result["corners"].append({"x": float(x), "y": float(y), "edgeIndices": indices,
                                      "confidence": round(confidence, 3)})
        families, result["vanishingPoints"] = frame_perspective(
            lines, lengths, raster, origin, pixel_scale, frame_size, perspective)
        if families:
            result["perspectiveFamilies"] = families
        if links := guide_links(raster, lines, lengths, corners):
            result["guideLinks"] = [{
                "points": np.round(normalized_points([a, b], origin, pixel_scale, frame_size), 5).tolist(),
                "edgeIndices": indices, "basis": reason, "support": round(support, 3),
                "angleDeg": round((source_angle(b - a, pixel_scale) + 90) % 180 - 90, 1),
            } for a, b, indices, reason, support in links]
        structural = perspective != "legacy"
        # Face observations are relative to the full frame, including letterboxing.
        face_bounds = []
        if faces:
            sx, sy = frame_size / pixel_scale
            ox, oy = origin
            for x, y, w, h in faces:
                face_bounds.append((x * sx - ox, y * sy - oy, (x + w) * sx - ox, (y + h) * sy - oy))
        surfaces = detect_surfaces(raster, gray, lines, corners, structural=structural, face_bounds=face_bounds)
        if structural and color_grid_enabled():
            surfaces, skyline, boundaries = enrich_outdoor_surfaces(raster, surfaces)
            if boundaries:
                result["roadBoundaries"] = [
                    {**boundary, "points": np.round(normalized_points(
                        boundary["points"], origin, pixel_scale, frame_size), 5).tolist()}
                    for boundary in boundaries
                ]
            if skyline:
                result["landscape"] = {"basis": "lab-grid-skyline", "skyline": [
                    np.round(normalized_points(segment, origin, pixel_scale, frame_size), 5).tolist()
                    for segment in skyline
                ]}
        if surfaces:
            result["surfaces"] = []
            field = None
            for surface in surfaces:
                record = reported_surface(surface, origin, pixel_scale, frame_size, lines, families)
                kind, polygon = surface[:2]
                texture_patch = surface[5] if len(surface) > 5 else polygon
                if structural and len(texture_patch) == 4 and kind in {"road", "fence"}:
                    if field is None:
                        field = texture_scratch.field(gray) if texture_scratch is not None else orientation_field(gray)
                    trends = measured_trends(gray, texture_patch, kind, field=field)
                    if trends:
                        record["textureDirections"] = [
                            reported_direction(points, offset, support, origin, pixel_scale, frame_size)
                            for points, offset, support in trends
                        ]
                result["surfaces"].append(record)
    if rhythm:
        for index, group in enumerate(find_rhythms(raster), 1):
            positions = normalized_points(group["points"], origin, pixel_scale, frame_size).clip(0, 1)
            corners = group["sizes"] / 2
            upper = normalized_points(group["points"] - corners, origin, pixel_scale, frame_size).clip(0, 1)
            lower = normalized_points(group["points"] + corners, origin, pixel_scale, frame_size).clip(0, 1)
            boxes = np.concatenate((upper, lower - upper), axis=1)
            step = np.linalg.norm(group["axis"] * pixel_scale) * group["step"]
            dx, dy = group["axis"] * pixel_scale
            result["rhythms"].append({
                "id": index, "points": [{"x": float(x), "y": float(y)} for x, y in positions],
                "motifBoxes": np.round(boxes, 5).tolist(),
                "stepPx": round(float(step), 2), "angleDeg": round(float(np.degrees(np.arctan2(dy, dx))), 2),
                "confidence": round(float(group["confidence"]), 3),
                "matchScore": round(group["matchScore"], 3), "spacingDeviation": round(group["spacingDeviation"], 3),
            })
    return result
