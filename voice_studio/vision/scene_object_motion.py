"""Measure scene-relative displacement from tracked boxes and supported background geometry."""

from bisect import bisect_left
from collections import defaultdict
from itertools import combinations
from math import cos, hypot, isfinite, radians, sin

from voice_studio.vision.track_clarity_plan import object_observations, person_observations

GROUND_LABELS = {"person", "bicycle", "motorcycle", "car", "truck", "bus", "horse", "cow", "sheep", "dog"}


def nearest_sample(rows, stamps, moment, maximum):
    """Find the closest measured position within a fraction of the camera interval."""
    index = bisect_left(stamps, moment)
    choices = rows[max(0, index - 1):index + 1]
    if not choices:
        return None
    sample = min(choices, key=lambda row: abs(row[0] - moment))
    return sample if abs(sample[0] - moment) <= maximum else None


def foot(box, ground):
    """Use ground contact for supported classes and the center for other objects."""
    x, y, width, height = box
    return x + width / 2, y + height * (1 if ground else .5)


def background_position(point, motion, aspect):
    """Apply the measured background similarity to a position on the earlier image."""
    x, y = (point[0] - .5) * aspect, point[1] - .5
    angle = radians(motion["rollDeg"])
    scale = motion["scale"]
    return ((x * cos(angle) - y * sin(angle)) * scale / aspect + .5 + motion["shiftX"],
            (x * sin(angle) + y * cos(angle)) * scale + .5 + motion["shiftY"])


def inside_road(polygon, point):
    """Check the foot point against a convex road polygon in either orientation."""
    x, y = point
    edges = zip(polygon, [*polygon[1:], polygon[0]])
    offsets = [(b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]) for a, b in edges]
    return min(offsets) >= -.0005 or max(offsets) <= .0005


def road_position(geometry, origin, position, reference_ms):
    """Use a verified road-plane projection only inside the recorded road surface."""
    for surface in geometry.get("surfaces", ()):
        matrix = surface.get("localTransform")
        polygon = surface.get("polygon")
        if (surface["kind"] != "road" or not matrix or not polygon
                or surface.get("confirmation", {}).get("fromMs") != reference_ms
                or not inside_road(polygon, position)):
            continue
        x, y = origin
        u, v, w = [row[0] * x + row[1] * y + row[2] for row in matrix]
        if abs(w) < 1e-6:
            continue
        projected = u / w, v / w
        if all(isfinite(value) for value in projected) and inside_road(polygon, projected):
            return projected
    return None


def supported_horizon(geometry, aspect):
    """Return a near-horizontal line through two separately supported vanishing directions."""
    points = [row for row in geometry.get("vanishingPoints", ())
              if row["support"] >= 4 and row["confidence"] >= .30 and .12 <= row["y"] <= .64]
    for first, second in combinations(points, 2):
        if set(first["edgeIndices"]) & set(second["edgeIndices"]):
            continue
        dx, dy = second["x"] - first["x"], second["y"] - first["y"]
        if .22 <= abs(dx) <= 2.4 and abs(dy) <= abs(dx) * aspect * .20:
            slope = dy / dx
            return first["y"] - slope * first["x"], slope
    return None


def boundary_candidates(edges, contact_y):
    """Keep inclined segments that reach the neighborhood of the contact point."""
    candidates = []
    for index, edge in enumerate(edges):
        x1, y1, x2, y2 = (edge[key] for key in ("x1", "y1", "x2", "y2"))
        dx, dy = x2 - x1, y2 - y1
        length = hypot(dx, dy)
        if length < .115 or abs(dy) < .075 or not min(y1, y2) - .085 <= contact_y <= max(y1, y2) + .16:
            continue
        slope = dx / dy
        if not .14 <= abs(slope) <= 3.5:
            continue
        offset = x1 - y1 * slope
        candidates.append((index, slope, offset, offset + contact_y * slope, length))
    return candidates


def scene_corridor(geometry, contact, horizon):
    """Find two visible boundaries around the contact that converge above it."""
    x, y = contact
    if not .49 <= y <= .96:
        return None
    edges = boundary_candidates(geometry.get("edges", ()), y)
    best = None
    supporting = [row for row in geometry.get("vanishingPoints", ()) if row["support"] >= 3]
    for left in edges:
        if not left[1] < 0 or left[3] >= x:
            continue
        for right in edges:
            if not right[1] > 0 or right[3] <= x:
                continue
            width = right[3] - left[3]
            if not .12 <= width <= .88:
                continue
            py = (right[2] - left[2]) / (left[1] - right[1])
            px = left[2] + py * left[1]
            if not -.12 <= px <= 1.12 or not .08 <= py <= min(.65, y - .10):
                continue
            if horizon and abs(py - (horizon[0] + px * horizon[1])) > .13:
                continue
            indices = {left[0], right[0]}
            agreement = any(hypot(px - vp["x"], py - vp["y"]) <= .09 and
                            bool(indices & set(vp["edgeIndices"])) for vp in supporting)
            score = left[4] + right[4] + .18 * agreement - .35 * abs(x - (left[3] + right[3]) / 2)
            if best is None or best[0] < score:
                best = score, (px, py), sorted(indices)
    if best is not None:
        return best[1], best[2]
    return None


def classify_displacement(delta, position, convergence, aspect):
    """Compare the compensated displacement to the ray toward the convergence point."""
    delta_x, delta_y = delta[0] * aspect, delta[1]
    ray_x, ray_y = (convergence[0] - position[0]) * aspect, convergence[1] - position[1]
    alignment = (delta_x * ray_x + delta_y * ray_y) / (hypot(delta_x, delta_y) * hypot(ray_x, ray_y))
    if alignment >= .78:
        return "toward-convergence"
    if alignment <= -.78:
        return "away-from-convergence"
    return "across-corridor" if abs(alignment) <= .42 else "oblique"


def vertical_reference(geometry, position, delta, aspect):
    """Recognize transverse movement against long vertical structural edges."""
    edges = []
    for index, edge in enumerate(geometry.get("edges", ())):
        dx, dy = edge["x2"] - edge["x1"], edge["y2"] - edge["y1"]
        if abs(dy) >= .11 and abs(dx * aspect) <= .16 * abs(dy):
            edges.append((index, abs(dy), (edge["x1"] + edge["x2"]) / 2))
    if len(edges) < 2 or abs(delta[1]) > abs(delta[0]) * aspect * .30:
        return None
    primary = max(edges, key=lambda row: row[1])
    if primary[1] < .23 or abs(position[0] - primary[2]) > .50:
        return None
    neighbors = [row for row in edges if row != primary and abs(row[2] - primary[2]) <= .16]
    if not neighbors:
        return None
    return [primary[0], max(neighbors, key=lambda row: row[1])[0]]


def track_positions(report):
    """Index measured object and person histories, excluding extrapolated object boxes."""
    grouped = defaultdict(list)
    for kind, observations in (("object", object_observations(report)), ("person", person_observations(report))):
        for stamp, track, box, label, score in observations:
            grouped[kind, track, label].append((stamp, box, score))
    index = {}
    for key, positions in grouped.items():
        if len(positions) >= 2:
            positions.sort(key=lambda row: row[0])
            index[key] = positions, [row[0] for row in positions]
    return index


def measure_sample(row, histories, cuts, aspect):
    """Compare aligned observations only inside one measured camera interval."""
    motion = row.get("cameraMotion") or {}
    if motion.get("status") != "ok" or motion["confidence"] < .60:
        return []
    start, end = motion["startMs"], motion["endMs"]
    tolerance = min(155, (end - start) * .34)
    horizon = supported_horizon(row, aspect)
    measured = []
    for (kind, track, label), (positions, stamps) in histories.items():
        first = nearest_sample(positions, stamps, start, tolerance)
        last = nearest_sample(positions, stamps, end, tolerance)
        if not first or not last or not first[0] < last[0] or any(first[0] < cut <= last[0] for cut in cuts):
            continue
        ground = kind == "person" or label in GROUND_LABELS
        position = foot(last[1], ground)
        origin = foot(first[1], ground)
        local = road_position(row, origin, position, start) if ground and first[0] == start and last[0] == end else None
        aligned = local or background_position(origin, motion, aspect)
        delta = position[0] - aligned[0], position[1] - aligned[1]
        distance = hypot(delta[0] * aspect, delta[1]) / hypot(aspect, 1)
        if not .012 <= distance <= .22:
            continue
        facts = {"kind": kind, "track": track, "label": label, "startMs": first[0], "endMs": last[0],
                 "from": aligned, "to": position, "direction": "screen-plane",
                 "basis": "same-shot-road-plane" if local is not None else "background-features",
                 "distance": round(distance, 4)}
        if ground and (corridor := scene_corridor(row, position, horizon)):
            point, edges = corridor
            facts.update(direction=classify_displacement(delta, position, point, aspect),
                         convergence=point, edgeIndices=edges)
            if horizon:
                facts["horizon"] = [[0, horizon[0]], [1, horizon[0] + horizon[1]]]
        elif ground and (edges := vertical_reference(row, position, delta, aspect)):
            facts.update(direction="across-verticals", edgeIndices=edges)
        measured.append(facts)
    return sorted(measured, key=lambda fact: -fact["distance"])[:6]


def add_scene_object_motion(layer, report, source_size):
    """Enrich geometry with optional measurements while preserving all detector outputs."""
    if not source_size or not all(source_size):
        return
    histories = track_positions(report)
    if not histories:
        return
    cuts = set(layer.get("shotStartsMs", ()))
    aspect = source_size[0] / source_size[1]
    for row in layer["samples"]:
        if motion := measure_sample(row, histories, cuts, aspect):
            row["objectMotion"] = motion
