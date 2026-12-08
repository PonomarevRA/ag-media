"""Qualify observed screen tiles with local repeat spacing and image motifs."""

from math import hypot

import cv2
import numpy as np

from voice_studio.vision.frame_rhythm import find_rhythms
from voice_studio.vision.scene_objects import containing_fraction, iou

MAX_SHAPES = 80
AXIS_TOLERANCE = .24


def box_center(box):
    """Return the center of a measured pixel rectangle."""
    x, y, w, h = box
    return x + w / 2, y + h / 2


def comparable_shape(first, second):
    """Compare approximate sizes, allowing the contours of two tiles to differ slightly."""
    return all(.72 <= a / b <= 1.39 for a, b in zip(first[2:], second[2:]))


def unique_shapes(boxes):
    """Keep the enclosing contour when edge and threshold passes see the same shape."""
    selected = []
    for box in sorted(set(boxes), key=lambda item: (-item[2] * item[3], item[1], item[0])):
        if all(containing_fraction(other, box) < .82 and iou(other, box) < .63 for other in selected):
            selected.append(box)
        if len(selected) == MAX_SHAPES:
            break
    return selected


def tighten_wide_outline(box, edges):
    """Remove hanging decorations when most of the lower border closes above them."""
    x, y, w, h = box
    inset = round(.08 * w)
    min_y = y + h - min(42, round(.15 * h))
    for row in range(y + h - 1, min_y - 1, -1):
        strip = edges[row - 2:row + 3, x + inset:x + w - inset]
        if (strip > 0).any(axis=0).mean() >= .55:
            return x, y, w, row - y + 1
    return box


def weak_panel_outlines(crop):
    """Measure low-contrast tiles and substantial enclosed visual blocks in the local panel."""
    height, width = crop.shape[:2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(gray, 16, 40)
    # Closing bridges single compression gaps while leaving whole missing cells empty.
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    tiles, regions = [], []
    for contour in contours:
        x, y, w, h = box = cv2.boundingRect(contour)
        if x < 2 or y < 2 or x + w > width - 2 or y + h > height - 2:
            continue
        if max(23, .052 * width) <= w <= .40 * width and max(20, .030 * height) <= h <= .18 * height:
            if .65 <= w / h <= 1.95 and cv2.contourArea(contour) >= .65 * w * h:
                tiles.append(box)
        if .43 * width <= w <= .92 * width and .19 * height <= h <= .46 * height:
            if 1.25 <= w / h <= 3.5 and cv2.contourArea(contour) >= .82 * w * h:
                regions.append(tighten_wide_outline(box, edges))
    return edges, unique_shapes(tiles), unique_shapes(regions)[:3]


def aligned_rows(boxes):
    """Return horizontal rows supported by three or more comparable observed boxes."""
    rows = []
    for box in sorted(boxes, key=lambda item: (box_center(item)[1], item[0])):
        cy = box_center(box)[1]
        for row in rows:
            first = row[0]
            if abs(cy - box_center(first)[1]) <= first[3] * .30 and comparable_shape(first, box):
                row.append(box)
                break
        else:
            rows.append([box])
    found = []
    for row in rows:
        row.sort(key=lambda item: box_center(item)[0])
        sequences = []
        for index in range(len(row) - 2):
            left, middle, right = row[index:index + 3]
            xs = [box_center(box)[0] for box in (left, middle, right)]
            first, second = xs[1] - xs[0], xs[2] - xs[1]
            if min(first, second) < left[2] * .8 or max(first, second) > min(first, second) * 1.24:
                continue
            if sequences and index <= sequences[-1][1] - 2:
                sequences[-1] = (sequences[-1][0], index + 3)
            else:
                sequences.append((index, index + 3))
        found.extend(row[start:end] for start, end in sequences)
    return found


def row_measurement(row):
    """Measure the median horizontal pitch from actual neighboring rectangle centers."""
    centers = [box_center(box)[0] for box in row]
    return "horizontal", float(np.median(np.diff(centers))), len(row)


def isolated_row(row, edges):
    """Check the gaps between shapes so that components of a printed headline do not look like tiles."""
    for first, second in zip(row, row[1:]):
        x1, x2 = first[0] + first[2] + 3, second[0] - 3
        top = round(max(first[1] + first[3] * .19, second[1] + second[3] * .19))
        bottom = round(min(first[1] + first[3] * .81, second[1] + second[3] * .81))
        gap = edges[top:bottom, x1:x2]
        if gap.size and (gap > 0).any(axis=0).mean() > .46:
            return False
    return True


def repeated_grid(rows, boxes):
    """Use repeated columns across two measured rows to retain additional visible tile borders."""
    supported = {}
    for index, upper in enumerate(rows):
        a_center = float(np.median([box_center(box)[1] for box in upper]))
        for lower in rows[index + 1:]:
            if not comparable_shape(upper[0], lower[0]):
                continue
            b_center = float(np.median([box_center(box)[1] for box in lower]))
            step = b_center - a_center
            tile_height = (upper[0][3] + lower[0][3]) / 2
            if not .86 * tile_height <= step <= 3.15 * tile_height:
                continue
            upper_columns = [box_center(box)[0] for box in upper]
            lower_columns = [box_center(box)[0] for box in lower]
            tolerance_x = .17 * min(upper[0][2], lower[0][2])
            if sum(any(abs(x - other) <= tolerance_x for other in upper_columns) for x in lower_columns) < 2:
                continue
            for box in upper + lower:
                supported.setdefault(box, ("low-contrast-outline-in-repeated-row", row_measurement(upper if box in upper else lower)))
            matched_rows = {0, 1}
            additions = []
            for box in boxes:
                if not comparable_shape(upper[0], box):
                    continue
                x, y = box_center(box)
                phase = round((y - a_center) / step)
                aligned = abs(y - a_center - phase * step) <= .17 * tile_height
                if -3 <= phase <= 4 and aligned and any(abs(x - col) <= tolerance_x for col in upper_columns + lower_columns):
                    matched_rows.add(phase)
                    additions.append(box)
            for box in additions:
                supported.setdefault(box, ("visible-shape-on-repeated-grid", ("vertical", step, len(matched_rows))))
    return supported


def motif_measurements(crop, scope, frame_rhythms, *, probe_locally):
    """Project whole-frame motifs or search the already qualified panel on demand."""
    if probe_locally:
        return [group["points"] for group in find_rhythms(crop) if group["confidence"] >= .83]
    height, width = crop.shape[:2]
    left, top, span, extent = scope
    groups = []
    for group in frame_rhythms or ():
        if group["confidence"] < .83:
            continue
        points = [((p["x"] - left) * width / span, (p["y"] - top) * height / extent) for p in group["points"]
                  if left <= p["x"] <= left + span and top <= p["y"] <= top + extent]
        if len(points) >= 3:
            groups.append(np.array(points))
    return groups


def motif_boxes(crop, scope, frame_rhythms, boxes, *, probe_locally):
    """Accept a motif only where at least three independent, similarly sized contours coincide."""
    supported = {}
    for points in motif_measurements(crop, scope, frame_rhythms, probe_locally=probe_locally):
        dx, dy = points[-1] - points[0]
        axis = int(abs(dy) > abs(dx))
        if abs((dy, dx)[axis]) > .13 * abs((dx, dy)[axis]):
            continue
        found = []
        for px, py in points:
            options = []
            for box in boxes:
                x, y, w, h = box
                if not (x - .10 * w <= px <= x + 1.10 * w and y - .10 * h <= py <= y + 1.10 * h):
                    continue
                if found and not comparable_shape(found[0], box):
                    continue
                cx, cy = box_center(box)
                options.append((hypot((px - cx) / w, (py - cy) / h), box))
            if options:
                match = min(options)[1]
                if match not in found:
                    found.append(match)
        if len(found) < 3:
            continue
        positions = sorted(box_center(box)[axis] for box in found)
        gaps = np.diff(positions)
        step = float(gaps.min())
        if step < .82 * min(box[axis + 2] for box in found):
            continue
        multiples = np.rint(gaps / step)
        if multiples.max() > 3 or np.max(np.abs(gaps / step - multiples)) > AXIS_TOLERANCE:
            continue
        cross_axis = [box_center(box)[1 - axis] for box in found]
        if max(cross_axis) - min(cross_axis) > AXIS_TOLERANCE * min(box[3 - axis] for box in found):
            continue
        for box in found:
            supported[box] = ("outline-and-panel-rhythm", ("horizontal", "vertical")[axis], step, len(found))
    return supported


def panel_rhythm_evidence(crop, scope, icons, frame_rhythms, *, contour_count):
    """Combine regular contour rows and panel-scoped evidence without predicting missing cell boxes."""
    strong = unique_shapes(icons)
    edges, weak, wide_blocks = weak_panel_outlines(crop)
    cells = {}
    for row in aligned_rows(strong):
        if not isolated_row(row, edges):
            continue
        for box in row:
            cells[box] = ("similar-shapes-in-regular-row", *row_measurement(row))
    weak = [box for box in weak if all(iou(box, other) < .66 for other in strong)]
    boxes = unique_shapes(strong + weak)
    rows = [row for row in aligned_rows(boxes) if isolated_row(row, edges)]
    new = repeated_grid(rows, boxes)
    for box, (basis, measurement) in new.items():
        if basis == "low-contrast-outline-in-repeated-row" and box in strong:
            basis = "similar-shapes-in-regular-row"
        cells.setdefault(box, (basis, *measurement))
    if len(cells) < 3 and len(boxes) >= 3 and contour_count + len(wide_blocks) >= 2:
        possible_columns = aligned_rows([(y, x, h, w) for x, y, w, h in boxes])
        probe_locally = bool(rows or possible_columns)
    else:
        probe_locally = False
    motifs = motif_boxes(crop, scope, frame_rhythms, boxes, probe_locally=False) if frame_rhythms else {}
    if not motifs and probe_locally:
        motifs = motif_boxes(crop, scope, None, boxes, probe_locally=True)
    for box, evidence in motifs.items():
        cells.setdefault(box, evidence)
    return cells, wide_blocks
