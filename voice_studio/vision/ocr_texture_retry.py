"""Prepare texture-assisted OCR retries for an already tracked line."""

from math import ceil

import cv2
import numpy as np

from voice_studio.vision.frame_texture_grid import measure_texture_grid


def projected_tilt(gray, seed=None):
    """Require a sharper row projection before rotating a candidate text line."""
    height, width = gray.shape
    scale = min(1., 256 / width)
    if scale < 1.:
        gray = cv2.resize(gray, (round(width * scale), max(8, round(height * scale))), interpolation=cv2.INTER_AREA)
    detail = cv2.absdiff(gray, cv2.GaussianBlur(gray, (0, 0), 2.3))
    height, width = detail.shape
    center = (width / 2, height / 2)
    straight = float(detail.mean(axis=1).var())
    candidates = (-12., -9., -6., -3., 3., 6., 9., 12.)
    if seed is not None:
        candidates = tuple(angle for angle in (seed - 3., seed, seed + 3.) if 3. <= abs(angle) <= 13.)
    best, score = None, straight * 1.18
    for angle in candidates:
        matrix = cv2.getRotationMatrix2D(center, angle, 1.)
        rotated = cv2.warpAffine(detail, matrix, (width, height), flags=cv2.INTER_LINEAR)
        separation = float(rotated.mean(axis=1).var())
        if separation > score:
            best, score = angle, separation
    return best


def text_tilt(gray, *, scratch=None):
    """Find a small, consistently measured tilt across a line crop, or abstain."""
    if min(gray.shape) < 16 or gray.shape[1] < 1.8 * gray.shape[0]:
        return None
    grid = measure_texture_grid(gray, [0., 0., 1., 1.], scratch=scratch)
    votes = []
    for index, parent in enumerate(grid["cells"]):
        children = parent.get("children")
        for cell in children or (parent,):
            angle = cell["angleDeg"]
            if angle is None or cell["coherence"] < .52 or cell["strength"] < .033:
                continue
            # Both the sides of letters and their horizontal strokes describe the same tilt.
            tilt = (angle + 45.) % 90. - 45.
            weight = cell["strength"] * cell["coherence"] / (4 if children else 1)
            votes.append((tilt, weight, index % grid["columns"]))
    if len(votes) < 4 or len({column for _, _, column in votes}) < 3:
        return None
    # Low-weight accents and patch edges cannot overturn agreement across the line.
    total = sum(weight for _, weight, _ in votes)
    best = max(votes, key=lambda seed: sum(weight for angle, weight, _ in votes if abs(angle - seed[0]) <= 3.))
    nearby = [(angle, weight, column) for angle, weight, column in votes if abs(angle - best[0]) <= 3.]
    support = sum(weight for _, weight, _ in nearby)
    seed = None
    if support >= .72 * total and len({column for _, _, column in nearby}) >= 3:
        tilt = float(sum(angle * weight for angle, weight, _ in nearby) / support)
        if abs(tilt) < 2. or abs(tilt) > 16.:
            return None
        seed = tilt
    return projected_tilt(gray, seed)


def align_retry(image, degrees):
    """Rotate on an expanded canvas and keep a map to the unrotated normalized crop."""
    h, w = image.shape
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1.)
    corners = np.array([[[0., 0.], [w, 0.], [w, h], [0., h]]], dtype=np.float64)
    rotated = cv2.transform(corners, matrix)[0]
    lower, upper = rotated.min(axis=0), rotated.max(axis=0)
    matrix[:, 2] -= lower
    width, height = (ceil(value) for value in upper - lower)
    corrected = cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)
    inverse = cv2.invertAffineTransform(matrix)
    inverse[:, :2] *= [width, height]
    inverse /= np.array([[w], [h]])
    return corrected, inverse


def restore_retry_lines(lines, inverse):
    """Bring deskewed OCR boxes back to the coordinate system used by track verification."""
    if inverse is None:
        return lines
    restored = []
    for line in lines:
        x, y, w, h = line["box"]
        points = np.array([[[x, y], [x+w, y], [x+w, y+h], [x, y+h]]], dtype=np.float64)
        points = cv2.transform(points, inverse)[0].clip(0., 1.)
        lower, upper = points.min(axis=0), points.max(axis=0)
        if np.all(upper > lower):
            restored.append({**line, "box": [*lower.tolist(), *(upper - lower).tolist()]})
    return restored
