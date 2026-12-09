"""Carry a missing lane boundary across one verified pair of frames in a shot."""

from math import cos, radians, sin

import numpy as np

MEASURED = "measured-lane-paint"
TRANSFERRED = "same-shot-lane-transfer"


def project_boundary(points, motion, aspect):
    """Map normalized points using the camera similarity measured on the same pair."""
    points = np.asarray(points) - .5
    points[:, 0] *= aspect
    angle = radians(motion["rollDeg"])
    rotate = np.array([[cos(angle), sin(angle)], [-sin(angle), cos(angle)]])
    points = points @ rotate * motion["scale"]
    points[:, 0] /= aspect
    return points + [.5 + motion["shiftX"], .5 + motion["shiftY"]]


def paired_x(first, second):
    """Interpolate two visible line segments over their common measured vertical range."""
    low = max(min(first[:, 1]), min(second[:, 1]))
    high = min(max(first[:, 1]), max(second[:, 1]))
    if high - low < .065:
        return None
    rows = [low, high]
    first = first[first[:, 1].argsort()]
    second = second[second[:, 1].argsort()]
    return np.interp(rows, first[:, 1], first[:, 0]), np.interp(rows, second[:, 1], second[:, 0])


def carry_road_boundary(previous, current, motion, before, aspect):
    """Transfer a measured missing side only when its partner still lines up."""
    earlier = {row["side"]: row for row in previous.get("roadBoundaries", ()) if row["basis"] == MEASURED}
    observed = current.get("roadBoundaries", ())
    if len(earlier) != 2 or len(observed) != 1 or motion.get("status") != "ok" or motion["confidence"] < .72:
        return
    anchor = observed[0]
    side = anchor["side"]
    missing = "right" if side == "left" else "left"
    projected = project_boundary(earlier[side]["points"], motion, aspect)
    real = np.asarray(anchor["points"])
    aligned = paired_x(projected, real)
    if aligned is None or np.max(np.abs(aligned[0] - aligned[1])) > .022:
        return
    candidate = project_boundary(earlier[missing]["points"], motion, aspect)
    if not np.isfinite(candidate).all() or np.any((candidate < 0) | (candidate > 1)):
        return
    ordered = (real, candidate) if side == "left" else (candidate, real)
    measured = paired_x(*ordered)
    if measured is None:
        return
    far, near = measured[1] - measured[0]
    if .035 <= far < near <= .85:
        current["roadBoundaries"] = [anchor, {"side": missing, "points": np.round(candidate, 5).tolist(),
                                              "basis": TRANSFERRED, "fromMs": before}]
