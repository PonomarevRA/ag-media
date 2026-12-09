"""Compare local object texture axes after projecting an already verified crop match."""

from math import atan2, cos, degrees, hypot, radians, sin

import numpy as np

from voice_studio.vision.frame_texture_grid import measure_texture_grid

SIDE = 4
MIN_SHARED_CELLS = 4


def describe_edges(gray, interior, scratch=None):
    """Record crop-relative positions and dominant edge directions on the base grid."""
    grid = measure_texture_grid(gray, [0, 0, 1, 1], scratch=scratch, interior=interior)
    axes = []
    height, width = gray.shape
    for index, cell in enumerate(grid["cells"]):
        if cell["angleDeg"] is None:
            continue
        row, column = divmod(index, SIDE)
        area = interior[row * height // SIDE:(row + 1) * height // SIDE,
                        column * width // SIDE:(column + 1) * width // SIDE]
        if np.count_nonzero(area) < area.size / 2:
            continue
        axes.append({"cell": index, "angleDeg": float(cell["angleDeg"]),
                     "strength": float(cell["strength"]), "coherence": float(cell["coherence"])})
    return {"columns": SIDE, "rows": SIDE, "axes": axes} if axes else None


def axis_vector(angle):
    """Return the unit tangent of an undirected texture axis in image coordinates."""
    return np.array([cos(radians(angle)), sin(radians(angle))])


def project_axis(axis, size, transform):
    """Project a cell center and a short tangent to transport its local direction."""
    row, column = divmod(axis["cell"], SIDE)
    base = (np.array([column + .5, row + .5]) / SIDE) * size
    unit = axis_vector(axis["angleDeg"])
    coords = np.array([[*base, 1], [*(base + 3 * unit), 1]]) @ transform.T
    weights = coords[:, 2]
    if not np.isfinite(coords).all() or abs(weights).min() <= 1e-8 or weights[0] * weights[1] <= 0:
        return None
    points = coords[:, :2] / weights[:, None]
    displacement = points[1] - points[0]
    length = np.linalg.norm(displacement)
    if length <= 1e-6:
        return None
    return points[0], displacement / length, unit


def compare_edges(first, second, first_size, second_size, transform):
    """Report angular agreement only on overlapping cells of a verified projective match."""
    if first is None or second is None:
        return None
    target = {axis["cell"]: axis for axis in second["axes"]}
    shared = {}
    for axis in first["axes"]:
        projected = project_axis(axis, first_size, transform)
        if projected is None:
            continue
        point, transferred, source = projected
        relative = point / second_size
        if np.any(relative < 0) or np.any(relative >= 1):
            continue
        x, y = (relative * SIDE).astype(int)
        index = int(y * SIDE + x)
        other = target.get(index)
        if other is None:
            continue
        # Each target cell gets one vote, even if several source cells project into it.
        weight = min(axis["strength"] * axis["coherence"], other["strength"] * other["coherence"])
        if index not in shared or weight > shared[index][0]:
            cosine = min(1., abs(float(transferred @ axis_vector(other["angleDeg"]))))
            shared[index] = weight, cosine, source, transferred
    if len(shared) < MIN_SHARED_CELLS:
        return None
    total = sum(row[0] for row in shared.values())
    if total <= 0:
        return None
    agreement = sum(weight * cosine for weight, cosine, _, _ in shared.values()) / total
    cos_rotation = sin_rotation = 0.
    for weight, _, source, transferred in shared.values():
        cos_rotation += weight * float(source @ transferred)
        sin_rotation += weight * float(source[0] * transferred[1] - source[1] * transferred[0])
    rotation = None
    if agreement >= .75 and hypot(sin_rotation, cos_rotation) >= .8 * total:
        rotation = round(degrees(atan2(sin_rotation, cos_rotation)), 1)
    return {"basis": "projected-texture-axes", "sharedCells": len(shared),
            "agreement": round(float(agreement), 3), "rotationDeg": rotation}
