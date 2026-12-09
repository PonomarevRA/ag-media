"""Use bounded Lab cells to measure outdoor structure in the visible raster."""

import cv2
import numpy as np

from voice_studio.vision.frame_fences import masonry_section
from voice_studio.vision.frame_masonry_contours import roadside_contours, transverse_contour
from voice_studio.vision.spatial_color import lab_cells


LANDSCAPE_GRID_SIDE = 64


def skyline_from_cells(cells, width, height):
    """Follow a supported sky boundary and leave obscured columns disconnected."""
    rows, columns = cells.shape[:2]
    top = np.median(cells[:3], axis=0)
    sky = (top[:, 0] >= 110) & (top[:, 2] <= 130)
    if np.count_nonzero(sky) < .36 * columns:
        return []
    sky_color = np.median(top[sky], axis=0)
    sky &= (np.abs(top[:, 0] - sky_color[0]) < 49) & (np.abs(top[:, 2] - sky_color[2]) < 8)

    # A column can contain clouds above the skyline. Favor a sustained color change
    # below a sky-connected band and only allow the boundary to move gradually.
    strength = np.zeros((rows, columns), dtype=np.float32)
    for row in range(3, round(.70 * rows)):
        upper = cells[row - 3:row].mean(axis=0)
        lower = cells[row:row + 3].mean(axis=0)
        delta = upper - lower
        same_sky = (np.abs(upper[:, 2] - sky_color[2]) < 9) & (upper[:, 0] >= np.maximum(top[:, 0] - 29, sky_color[0] - 38))
        land = (delta[:, 2] <= -2.8) | (delta[:, 0] >= 22)
        score = .36 * np.maximum(delta[:, 0], 0) + 1.5 * np.maximum(-delta[:, 2], 0)
        strength[row] = np.minimum(score, 32) * (sky & same_sky & land)

    # Use local continuity to suppress isolated roof corners, signs and cloud edges.
    candidates = strength[3:round(.70 * rows)]
    costs = candidates[:, 0].copy()
    path = np.empty_like(candidates, dtype=np.int16)
    positions = np.arange(len(costs))
    offsets = np.arange(-3, 4)
    neighbors = np.clip(positions[:, None] + offsets, 0, len(costs) - 1)
    for column in range(1, columns):
        alternatives = costs[neighbors] - 2.4 * np.abs(offsets)
        choice = np.argmax(alternatives, axis=1)
        path[:, column] = neighbors[positions, choice]
        costs = alternatives[positions, choice] + candidates[:, column]
    selected = np.empty(columns, dtype=np.int16)
    selected[-1] = np.argmax(costs)
    for column in range(columns - 1, 0, -1):
        selected[column - 1] = path[selected[column], column]
    supported = candidates[selected, np.arange(columns)] >= 10
    return skyline_segments(selected + 3, supported, width, height, rows)


def skyline_segments(rows, supported, width, height, grid_rows):
    """Serialize only contiguous runs with enough measured boundary support."""
    breaks = np.flatnonzero(np.diff(np.r_[False, supported, False]))
    segments = []
    measured_columns = 0
    for first, end in breaks.reshape(-1, 2):
        if end - first < 7:
            continue
        measured_columns += end - first
        count = min(8, 2 + (end - first) // 5)
        indices = np.linspace(first, end - 1, count).astype(int)
        points = [[(column + .5) * width / len(rows), rows[column] * height / grid_rows]
                  for column in indices]
        segments.append(points)
    if measured_columns < .25 * len(rows):
        return []
    return segments


def masonry_from_grid(raster, cells, road):
    """Find a long stone boundary from repeated masonry profiles outside a known road."""
    height, width = raster.shape[:2]
    if width < 1.25 * height:
        return None
    ground = cells[-6:]
    grass = float(np.median(ground[:, :, 2]))
    if grass < 132 or np.mean((ground[:, :, 1] <= 125) & (ground[:, :, 2] >= 133)) < .45:
        return None
    lab = cv2.cvtColor(raster, cv2.COLOR_BGR2Lab)
    runs = []
    run = []
    for x in np.linspace(.035 * width, .965 * width, 24).astype(int):
        intersects_road = road is not None and road[:, 0].min() - .023 * width < x < road[:, 0].max() + .023 * width
        point = None
        if not intersects_road:
            point = masonry_section(lab, x, grass) if road is not None else transverse_masonry(lab, x)
        if point is not None and run:
            discontinuity = np.max(np.abs(np.asarray(point[1:]) - run[-1][1:]))
            if discontinuity > .13 * height:
                runs.append(run)
                run = []
        if point is None:
            if run:
                runs.append(run)
                run = []
        else:
            run.append(point)
    if run:
        runs.append(run)
    best = max(runs, key=len, default=[])
    if len(best) < 5:
        return None
    x, upper, lower = np.asarray(best).T
    if np.median(lower - upper) < .065 * height:
        return None
    upper = cv2.medianBlur(upper.astype(np.float32), 3).ravel()
    lower = cv2.medianBlur(lower.astype(np.float32), 3).ravel()
    if min(lower - upper) < .035 * height:
        return None
    endpoints = x[[0, -1]]
    upper_edge, lower_edge = [np.polyval(np.polyfit(x, edge, 1), endpoints) for edge in (upper, lower)]
    if np.min(lower_edge - upper_edge) < .035 * height:
        return None
    polygon = np.array([[x[0], upper_edge[0]], [x[-1], upper_edge[1]],
                        [x[-1], lower_edge[1]], [x[0], lower_edge[0]]])
    return "fence", polygon, .70, [], "lab-grid-masonry"



def transverse_masonry(lab, x):
    """Detect textured cool masonry between warmer surrounding land bands."""
    height, width = lab.shape[:2]
    radius = max(2, round(.014 * width))
    strip = lab[:, x - radius:x + radius]
    colors = np.median(strip, axis=1)
    light, warmth = colors[:, 0], colors[:, 2]
    detail = np.percentile(strip[:, :, 0], 80, axis=1) - np.percentile(strip[:, :, 0], 20, axis=1)
    band = max(5, round(.037 * height))
    sky_limit = round(.46 * height)
    best = None
    for top in range(sky_limit, round(.78 * height), 2):
        above, below = slice(top - band, top), slice(top + 2, top + band + 2)
        color_gap = float(np.median(warmth[above]) - np.median(warmth[below]))
        light_gap = float(np.median(light[above]) - np.median(light[below]))
        if color_gap < 5 or light_gap < 16 or np.median(detail[below]) < 11:
            continue
        base = None
        for end in range(top + 2 * band, min(top + 6 * band, height - band), 2):
            if np.median(warmth[end:end + band]) >= np.median(warmth[below]) + 6:
                base = end
                break
        if base is None:
            continue
        score = color_gap + .22 * light_gap
        if best is None or score > best[0]:
            best = score, top, base
    return None if best is None else (x, best[1], best[2])


def refine_ruts_with_grid(raster, cells, road):
    """Refit each observed rut using local color and keep the original vertical extent."""
    lab = cv2.cvtColor(raster, cv2.COLOR_BGR2Lab)
    original = road[1]
    refined = original.copy()
    for top, bottom in ((0, 3), (1, 2)):
        refined[[top, bottom], 0] = fit_rut(lab, cells, original[[top, bottom]])
    near_span = refined[2, 0] - refined[3, 0]
    far_span = refined[1, 0] - refined[0, 0]
    if not 0 < far_span < .88 * near_span or np.max(np.abs(original - refined)) < 2:
        return road
    return road[0], refined, road[2], road[3], "paired-ruts-lab-grid"


def fit_rut(lab, cells, edge):
    """Fit a small correction only when separated bands agree on an observed rut."""
    vertical = edge[:, 1]
    lower = min(lab.shape[0] - 3, round(vertical[1]) - 2)
    samples = np.linspace(max(2, round(vertical[0])), lower, 14).astype(int)
    expected = np.interp(samples, vertical, edge[:, 0])
    reach = max(4, round(.018 * lab.shape[1]))
    points = []
    for y, x in zip(samples, expected):
        point = rut_at(lab, cells, y, int(x), reach)
        if point is not None:
            points.append((y, point - x))
    if len(points) < 6:
        return edge[:, 0]
    observed, residual = np.asarray(points).T
    if np.ptp(observed) < .64 * np.ptp(vertical):
        return edge[:, 0]
    fit = np.polyfit(observed, residual, 1)
    errors = np.abs(residual - np.polyval(fit, observed))
    keep = errors <= max(3, .56 * reach)
    if np.count_nonzero(keep) < 5 or not keep[:2].any() or not keep[-2:].any():
        return edge[:, 0]
    correction = np.polyval(np.polyfit(observed[keep], residual[keep], 1), vertical)
    return edge[:, 0] + np.clip(correction, -reach, reach)


def rut_at(lab, cells, y, center, reach):
    """Measure a pale wheel rut against the nearby Lab grid rather than the whole frame."""
    height, width = lab.shape[:2]
    left, right = max(1, center - reach), min(width - 1, center + reach + 1)
    if right - left < 3:
        return None
    row = min(cells.shape[0] - 1, round(y * cells.shape[0] / height))
    cell = int(np.clip(center * cells.shape[1] / width, 0, cells.shape[1] - 1))
    side = max(2, round(reach * cells.shape[1] / width) + 1)
    local = cells[row, max(0, cell - side):cell + side + 1]
    ground = np.median(local, axis=0)
    if ground[2] < 129:
        return None
    pixels = lab[y - 2:y + 3, left:right].mean(axis=0)
    light_delta = pixels[:, 0] - ground[0]
    warmth_delta = ground[2] - pixels[:, 2]
    score = np.where((light_delta >= 9) & (warmth_delta >= 3),
                     light_delta + 2 * warmth_delta, -1)
    index = int(np.argmax(score))
    return index + left if score[index] >= 15 else None



def enrich_outdoor_surfaces(raster, surfaces):
    """Use local material evidence to extend observed ruts or propose painted lanes and masonry."""
    from voice_studio.vision.frame_lane_paint import painted_geometry

    height, width = raster.shape[:2]
    cells, _ = lab_cells(raster, LANDSCAPE_GRID_SIDE)
    skyline = skyline_from_cells(cells, width, height)
    road = next((surface for surface in surfaces if surface[0] == "road"), None)
    if road is not None and road[4] == "paired-ruts-trend":
        refined = refine_ruts_with_grid(raster, cells, road)
        if refined is not road:
            surfaces = [refined if item is road else item for item in surfaces]
            road = refined
    # Painted lanes require color, measured stripes and perspective, including on flat asphalt.
    boundaries = []
    if road is None and np.median(cells[-12:, :, 0]) >= 44:
        road, boundaries = painted_geometry(raster)
        if road:
            surfaces = [*surfaces, road]
    if skyline and (road is None or road[4] in {"paired-ruts-trend", "paired-ruts-lab-grid"}):
        surfaces = add_masonry(raster, cells, surfaces, road)
    return surfaces, skyline, boundaries


def add_masonry(raster, cells, surfaces, road):
    """Prefer observed contours while retaining the geometric fence fallback."""
    fence = next((surface for surface in surfaces if surface[0] == "fence"), None)
    if fence is not None and fence[4] != "rough-boundary-beside-road":
        return surfaces
    ground = cells[-6:]
    warmth = float(np.median(ground[:, :, 2]))
    grassy = (ground[:, :, 1] <= 125) & (ground[:, :, 2] >= 133)
    if warmth < 132 or np.mean(grassy) < .45:
        return surfaces
    if road is not None:
        contours = roadside_contours(raster, warmth, road[1])
        if contours:
            if fence is not None:
                side = "left" if fence[1][:, 0].mean() < road[1][:, 0].mean() else "right"
                if any(item[4].endswith("-" + side) for item in contours):
                    surfaces = [item for item in surfaces if item is not fence]
            return [*surfaces, *contours]
    masonry = masonry_from_grid(raster, cells, road[1] if road is not None else None)
    if masonry is None:
        return surfaces
    if road is None:
        expanded = transverse_contour(raster, warmth, masonry[1])
        if expanded is not None:
            # Keep the directly measured strip for the four-point texture calculation.
            masonry = (*expanded, masonry[1])
    if fence is None:
        return [*surfaces, masonry]
    if np.ptp(masonry[1][:, 0]) > 1.15 * np.ptp(fence[1][:, 0]):
        return [masonry if item is fence else item for item in surfaces]
    return surfaces
