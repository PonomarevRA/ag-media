"""Find and rectify filmed displays from device proposals and visible bezel edges."""

import cv2
import numpy as np

DISPLAY_LABELS = frozenset({"laptop", "tv", "cell phone"})
MAX_EDGE_LINES = 12
ANALYSIS_SIDE = 650


def segment_families(gray):
    """Keep a bounded number of long edge segments in each orientation."""
    height, width = gray.shape
    detected = cv2.createLineSegmentDetector().detect(gray)[0]
    if detected is None:
        return (), ()
    segments = detected.reshape(-1, 2, 2)
    vectors = segments[:, 1] - segments[:, 0]
    lengths = np.linalg.norm(vectors, axis=1)
    horizontal = abs(vectors[:, 0]) >= abs(vectors[:, 1])
    families = []
    for mask, span in ((horizontal, width), (~horizontal, height)):
        indices = np.flatnonzero(mask & (lengths >= .12 * span))
        order = np.argsort(-lengths[indices], kind="stable")[:MAX_EDGE_LINES]
        families.append(segments[indices[order]])
    return families


def intersections(horizontal, vertical):
    """Intersect each transverse pair and reject pairs that are nearly parallel."""
    along = horizontal[:, 1] - horizontal[:, 0]
    sides = vertical[:, 1] - vertical[:, 0]
    offset = vertical[None, :, 0] - horizontal[:, None, 0]
    cross = along[:, None, 0] * sides[None, :, 1] - along[:, None, 1] * sides[None, :, 0]
    norms = np.linalg.norm(along, axis=1)[:, None] * np.linalg.norm(sides, axis=1)[None, :]
    cross = np.where(abs(cross) >= .60 * norms, cross, np.nan)
    distance = (offset[:, :, 0] * sides[None, :, 1] - offset[:, :, 1] * sides[None, :, 0]) / cross
    return horizontal[:, None, 0] + distance[:, :, None] * along[:, None]


EDGE_STATIONS = np.linspace(.07, .93, 24, dtype=np.float32)
EDGE_OFFSETS = np.arange(-3, 4, dtype=np.float32)


def edge_trace(gray, quad):
    """Check for a transverse brightness change along each proposed bezel side."""
    edges = np.roll(quad, -1, axis=0) - quad
    unit = edges / np.linalg.norm(edges, axis=1)[:, None]
    normals = unit[:, [1, 0]] * np.array([1, -1], np.float32)
    stations = quad[:, None, :] + EDGE_STATIONS[None, :, None] * edges[:, None, :]
    pixels = stations[:, None, :, :] + EDGE_OFFSETS[None, :, None, None] * normals[:, None, None, :]
    px, py = (np.ascontiguousarray(pixels[..., index].reshape(-1, len(EDGE_STATIONS)), dtype=np.float32)
              for index in (0, 1))
    bands = cv2.remap(gray, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    bands = bands.reshape(4, len(EDGE_OFFSETS), -1)
    contrast = cv2.absdiff(bands[:, 2:].reshape(-1, len(EDGE_STATIONS)),
                           bands[:, :-2].reshape(-1, len(EDGE_STATIONS))).reshape(4, -1, len(EDGE_STATIONS))
    return (contrast.max(axis=1) >= 13).mean(axis=1)


def fragmented_quads(gray, quads, support, quality):
    """Recover short visible bezel segments only when a wider pixel trace supports each edge."""
    possible = np.flatnonzero((support.min(axis=1) >= .34) & (support.mean(axis=1) >= .66))
    best = possible[np.argsort(-quality[possible], kind="stable")[:8]]
    accepted = []
    for index in best:
        coverage = edge_trace(gray, quads[index])
        if coverage.min() >= .40 and coverage.mean() >= .62:
            accepted.append(index)
    return quads[accepted], quality[accepted]


def candidate_quads(gray, horizontal, vertical, label):
    """Enumerate convex screen shapes and require measured support on all four edges."""
    height, width = gray.shape
    corners = intersections(horizontal, vertical)
    # Indexed pairs give top/bottom and left/right in the same image orientation.
    y_order = np.argsort(horizontal[:, :, 1].mean(axis=1))
    x_order = np.argsort(vertical[:, :, 0].mean(axis=1))
    high, low = np.triu_indices(len(y_order), 1)
    left, right = np.triu_indices(len(x_order), 1)
    top, bottom = y_order[high][:, None], y_order[low][:, None]
    left, right = x_order[left][None, :], x_order[right][None, :]
    quads = np.stack((corners[top, left], corners[top, right], corners[bottom, right], corners[bottom, left]), axis=2)
    inside = (quads >= 1).all(axis=(2, 3)) & (quads <= [width - 2, height - 2]).all(axis=(2, 3))
    if label == "laptop":
        # The screen sits above the body of the laptop. The front edge is usually stronger than the hinge.
        inside &= (quads[:, :, :2, 1].mean(axis=2) < .36 * height)
        inside &= (quads[:, :, 2:, 1].mean(axis=2) < .76 * height)
    h_ids, v_ids = np.where(inside)
    quads = quads[h_ids, v_ids]
    next_corner = np.roll(quads, -1, axis=1)
    edges = next_corner - quads
    lengths = np.linalg.norm(edges, axis=2)
    follows = np.roll(edges, -1, axis=1)
    convex = (edges[:, :, 0] * follows[:, :, 1] > edges[:, :, 1] * follows[:, :, 0]).all(axis=1)
    area = .5 * (quads[:, :, 0] * next_corner[:, :, 1] - quads[:, :, 1] * next_corner[:, :, 0]).sum(axis=1)
    valid = convex & (area >= .18 * width * height) & (lengths[:, [0, 2]].min(axis=1) >= .43 * width)
    valid &= lengths[:, [1, 3]].min(axis=1) >= .27 * height
    valid &= lengths.min(axis=1) >= 12
    quads, edges, lengths, area = quads[valid], edges[valid], lengths[valid], area[valid]
    h_ids, v_ids = h_ids[valid], v_ids[valid]
    segments = np.stack((horizontal[top[h_ids, 0]], vertical[right[0, v_ids]],
                         horizontal[bottom[h_ids, 0]], vertical[left[0, v_ids]]), axis=1)
    along = ((segments - quads[:, :, None]) * (edges / lengths[:, :, None])[:, :, None]).sum(axis=3)
    overlap = np.minimum(along.max(axis=2), lengths) - np.maximum(along.min(axis=2), 0)
    support = overlap / lengths
    # A long edge that crosses the screen is insufficient without coverage of every other side.
    valid = (support.min(axis=1) >= .40) & (support.mean(axis=1) >= .63)
    quality = .50 * support.mean(axis=1) + .20 * support.min(axis=1) + .30 * area / (width * height)
    if not valid.any():
        return fragmented_quads(gray, quads, support, quality)
    return quads[valid], quality[valid]


def find_display_quad(image, box, label):
    """Return four confirmed pixel corners for a tilted display within a device box."""
    height, width = image.shape[:2]
    x, y, w, h = box
    left, top = max(0, round((x - .04 * w) * width)), max(0, round((y - .04 * h) * height))
    right, bottom = min(width, round((x + 1.04 * w) * width)), min(height, round((y + 1.04 * h) * height))
    if right - left < 60 or bottom - top < 35:
        return None
    crop = image[top:bottom, left:right]
    scale = min(1., ANALYSIS_SIDE / max(crop.shape[:2]))
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    horizontal, vertical = segment_families(gray)
    if min(len(horizontal), len(vertical)) < 2:
        return None
    quads, quality = candidate_quads(gray, horizontal, vertical, label)
    if not len(quads):
        return None
    quad = quads[np.argmax(quality)]
    top_angle = abs(np.arctan2(*(quad[1] - quad[0])[::-1]))
    bottom_angle = abs(np.arctan2(*(quad[2] - quad[3])[::-1]))
    # Frontal screens already have an equivalent ordinary crop.
    if max(top_angle, bottom_angle) < .10 and abs(top_angle - bottom_angle) < .05:
        side_lengths = np.linalg.norm(quad[[3, 2]] - quad[[0, 1]], axis=1)
        if min(side_lengths) >= .92 * max(side_lengths) and max(abs(quad[[3, 2], 0] - quad[[0, 1], 0])) < .05 * gray.shape[1]:
            return None
    pixel_scale = (crop.shape[1] / gray.shape[1], crop.shape[0] / gray.shape[0])
    return (quad * pixel_scale + [left, top]).astype(np.float32)


def rectify_display(image, quad):
    """Warp the display into a bounded rectangle and retain its inverse transform."""
    top, right, bottom, left = np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)
    width, height = max(top, bottom), max(left, right)
    scale = min(960 / max(width, height), max(1., 720 / max(width, height)))
    width, height = round(width * scale), round(height * scale)
    rectangle = np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float32)
    matrix = cv2.getPerspectiveTransform(quad, rectangle)
    image = cv2.warpPerspective(image, matrix, (width, height), flags=cv2.INTER_CUBIC)
    return image, cv2.getPerspectiveTransform(rectangle, quad)
