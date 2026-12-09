"""Trace the visible stone surface on both sides of a measured rural road."""

import cv2
import numpy as np


MAX_CONTOUR_POINTS = 32


def stone_evidence(raster, ground_warmth, *, roadside=False):
    """Find textured Lab cells cooler than the grass, keeping pixels on the source raster."""
    lab = cv2.cvtColor(raster, cv2.COLOR_BGR2Lab).astype(np.float32)
    height, width = lab.shape[:2]
    light = lab[:, :, 0]
    smooth = cv2.GaussianBlur(light, (0, 0), max(1., width / 480))
    detail = cv2.blur(np.abs(light - smooth), (max(5, round(.018 * width)), max(5, round(.03 * height))))
    mean = cv2.blur(lab, (max(5, round(.021 * width)), max(5, round(.03 * height))))
    # On a roadside, the farther turf and the stone crest can touch in projection.
    chroma_a, chroma_b, texture = (122.5, 130., 4.2) if roadside else (121., 131., 3.7)
    cold = mean[:, :, 2] <= min(chroma_b, ground_warmth - 4)
    neutral = mean[:, :, 1] >= chroma_a
    return cold & neutral & (mean[:, :, 0] > 24) & (detail >= texture)


def roadside_limits(road, height, width):
    """Keep a buffer around the visible road and its far approach for each row."""
    rows = np.arange(height)
    left, right = (np.interp(rows, road[[top, bottom], 1], road[[top, bottom], 0])
                   for top, bottom in ((0, 3), (1, 2)))
    far_y = road[:2, 1].mean()
    near_margin = .035 * width
    far_margin = .087 * width
    margin = np.interp(rows, [far_y, road[2:, 1].mean()], [far_margin, near_margin])
    return left - margin, right + margin


def measured_contour(contour, height):
    """Keep turns at stone boundaries while bounding the overlay and report size."""
    for ratio in (.008, .012, .018, .025, .036):
        polygon = cv2.approxPolyDP(contour, max(1.5, ratio * height), True).reshape(-1, 2)
        if 4 <= len(polygon) <= MAX_CONTOUR_POINTS:
            return polygon
    return None


def roadside_contours(raster, ground_warmth, road):
    """Resolve each roadside independently and stop at unsupported gaps or image edges."""
    height, width = raster.shape[:2]
    mask = stone_evidence(raster, ground_warmth, roadside=True).astype(np.uint8)
    mask[:round(.35 * height)] = 0
    left, right = roadside_limits(road, height, width)
    x = np.arange(width)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                     (max(5, round(.017 * width)), max(5, round(.038 * height))))
    noise = max(3, round(.016 * height)) | 1
    opening = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (noise, noise))
    surfaces = []
    for side, allowed in (("left", x < left[:, None]), ("right", x > right[:, None])):
        local = mask * allowed
        local = cv2.morphologyEx(local, cv2.MORPH_OPEN, opening)
        local = cv2.morphologyEx(local, cv2.MORPH_CLOSE, kernel)
        local &= allowed
        contours, _ = cv2.findContours(local, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        measured = []
        for contour in contours:
            _, _, span, rise = cv2.boundingRect(contour)
            area = cv2.contourArea(contour)
            if span >= .075 * width and rise >= .075 * height and area >= .006 * width * height:
                measured.append((area, contour))
        if measured:
            _, strongest = max(measured, key=lambda item: item[0])
            polygon = measured_contour(strongest, height)
            if polygon is not None:
                surfaces.append(("fence", polygon, .73, [], f"lab-grid-masonry-{side}"))
    return surfaces


def transverse_contour(raster, ground_warmth, anchor):
    """Grow a transverse enclosure only through measured stone bands near its crest."""
    height, width = raster.shape[:2]
    evidence = stone_evidence(raster, ground_warmth).astype(np.float32)
    band_width = max(5, round(.035 * width))
    strength = cv2.blur(evidence, (band_width, max(3, round(.024 * height))))
    # Fit the original segment before extending past either of its ends.
    slope = (anchor[1, 1] - anchor[0, 1]) / max(1, anchor[1, 0] - anchor[0, 0])
    crest = anchor[0, 1] + (np.arange(width) - anchor[0, 0]) * slope
    reach = max(6, round(.064 * height))
    step = max(4, round(.012 * width))
    xs = np.r_[np.arange(0, width - 1, step), width - 1]
    sections = []
    for x in xs:
        estimate = round(crest[x])
        first = max(1, estimate - reach)
        stop = min(height, estimate + reach + 1)
        best = None
        for y in range(first, stop - 3):
            below = float(strength[y:y + 5, x].mean())
            if below < .24:
                continue
            above = float(strength[max(0, y - 6):y, x].mean())
            score = below - .69 * above - .13 * abs(y - estimate) / reach
            if best is None or score > best[0]:
                best = score, y
        if best is not None and best[0] >= .13:
            sections.append((x, best[1]))
    return transverse_polygon(raster, anchor, sections, step)


def transverse_polygon(raster, anchor, sections, step):
    """Connect adjacent crest readings and measure the lower edge near local stone texture."""
    height, width = raster.shape[:2]
    if len(sections) < 4:
        return None
    points = np.asarray(sections)
    gaps = np.flatnonzero(np.diff(points[:, 0]) > 4 * step) + 1
    runs = np.split(points, gaps)
    region = max(runs, key=lambda run: np.ptp(run[:, 0]))
    anchor_width = anchor[1, 0] - anchor[0, 0]
    if np.ptp(region[:, 0]) < 1.15 * anchor_width or len(region) < 6:
        return None
    xs = np.linspace(region[0, 0], region[-1, 0], min(16, len(region))).astype(int)
    filtered = cv2.medianBlur(region[:, 1].astype(np.float32), 3).ravel()
    top = np.interp(xs, region[:, 0], filtered)
    lab = cv2.cvtColor(raster, cv2.COLOR_BGR2Lab)
    width_support = max(4, round(.020 * width))
    bottom = []
    for x, y in zip(xs, top):
        x0, x1 = max(0, x - width_support), min(width, x + width_support + 1)
        row = round(y)
        thickness = transverse_depth(lab[:, x0:x1], row, height)
        bottom.append(min(height - 1, y + thickness))
    bottom = cv2.medianBlur(np.asarray(bottom, dtype=np.float32), 3).ravel()
    polygon = np.rint(np.column_stack((np.r_[xs, xs[::-1]], np.r_[top, bottom[::-1]]))).astype(np.int32)
    return "fence", polygon, .71, [], "lab-grid-masonry-contour"


def transverse_depth(strip, top, height):
    """Follow the cool stone body until its texture fades or it meets warmer ground."""
    start = max(6, round(.046 * height))
    stop = max(start + 2, round(.147 * height))
    light = strip[:, :, 0].astype(np.float32)
    warmth = np.median(strip[:, :, 2], axis=1)
    detail = np.mean(np.abs(light - cv2.GaussianBlur(light, (0, 0), 1.5)), axis=1)
    initial = float(np.median(warmth[top:top + start]))
    for offset in range(start, stop, 2):
        row = top + offset
        if row + 5 >= height:
            break
        if np.mean(warmth[row:row + 5]) >= initial + 4 or np.mean(detail[row:row + 5]) < 1.8:
            return offset
    return stop
