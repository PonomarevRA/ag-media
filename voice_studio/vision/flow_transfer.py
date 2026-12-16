"""Conservative, one-hop propagation of NanoDet boxes in a single shot."""
from copy import deepcopy
from numbers import Real

import cv2
import numpy as np

from voice_studio.vision.scene_objects import SIDE, STRONG_SCORE, resize_view

MIN_POINTS = 8
MAX_OBJECTS = 6
LK = dict(winSize=(15, 15), maxLevel=2,
          criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 15, .03))


def _box(item):
    """Reject unreliable anchors before spending time on image conversion."""
    if not isinstance(item, dict) or item.get("trackingProposalOnly"):
        return None
    if not isinstance(item.get("label"), str) or not item["label"].strip():
        return None
    values = item.get("box")
    if not isinstance(values, (list, tuple)) or len(values) != 4:
        return None
    score = item.get("score")
    for value in (*values, score):
        if isinstance(value, bool) or not isinstance(value, Real) or not 0 < value <= 1:
            return None
    x, y, w, h = values
    if score < STRONG_SCORE or x + w >= 1 or y + h >= 1:
        return None
    return np.array(values, dtype=np.float32)


def _corners(gray, bounds):
    """Track texture inside a detection, away from its potentially unrelated border."""
    x, y, w, h = bounds
    if min(w, h) < 24:
        return None
    left, top = int(x + .08 * w), int(y + .08 * h)
    right, bottom = int(x + .92 * w), int(y + .92 * h)
    points = cv2.goodFeaturesToTrack(gray[top:bottom, left:right], 36, .015, 4)
    if points is None or len(points) < MIN_POINTS:
        return None
    return points + np.array([left, top], dtype=np.float32)


def _tracks(first, second, points):
    """Run two sparse LK passes shared by all detections, checking both directions."""
    forward, valid, errors = cv2.calcOpticalFlowPyrLK(first, second, points, None, **LK)
    if forward is None or valid is None or errors is None:
        return None
    if not np.isfinite(forward).all():
        return None
    backward, returned, _ = cv2.calcOpticalFlowPyrLK(second, first, forward, None, **LK)
    if backward is None or returned is None:
        return None
    good = (valid.ravel() != 0) & (returned.ravel() != 0) & (errors.ravel() < 12)
    good &= np.linalg.norm((backward - points)[:, 0], axis=1) < .65
    good &= np.all((forward[:, 0] >= 0) & (forward[:, 0] < second.shape[::-1]), axis=1)
    return (forward - points)[:, 0], good


def _shift(points, offsets, good, bounds):
    """Require spatially distributed inliers that agree on a small translation."""
    if good.sum() < MIN_POINTS:
        return None
    shift = np.median(offsets[good], axis=0)
    if np.linalg.norm(shift) > min(12, .22 * min(bounds[2:])):
        return None
    inliers = good & (np.linalg.norm(offsets - shift, axis=1) < 1.25)
    if inliers.sum() < max(MIN_POINTS, .8 * len(points)):
        return None
    span = np.ptp(points[inliers, 0], axis=0)
    if np.any(span < .3 * bounds[2:]):
        return None
    return shift


def _consistent(delta):
    """Check both global change and local residuals, including chroma-only edits."""
    if max(cv2.mean(delta)[:3]) > 5:
        return False
    # A small new object or a partial occlusion can disappear in a global average.
    h, w = delta.shape[:2]
    tiles = cv2.resize(delta, (max(1, w // 8), max(1, h // 8)), interpolation=cv2.INTER_AREA)
    return tiles.max() <= 22


def _align(image, shift):
    """Translate a source view in model pixels without modifying shared BGR input."""
    transform = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
    return cv2.warpAffine(image, transform, image.shape[1::-1], borderMode=cv2.BORDER_REPLICATE)


def _project(first, second, bounds, shifts, objects):
    """Validate each translated crop and also require the remaining scene to agree."""
    height, width = first.shape[:2]
    scale = np.float32([width, height])
    background = cv2.absdiff(first, second)
    output = []
    for box, shift, item in zip(bounds, shifts, objects, strict=True):
        pos = box[:2] + shift
        far = pos + box[2:]
        if np.any(pos < 1) or np.any(far > scale - 1):
            return None
        x, y = np.ceil(pos).astype(int)
        right, bottom = far.astype(int)
        # Match the whole target area, not just the corners that survived tracking.
        aligned = _align(first, shift)
        area = np.s_[y:bottom, x:right]
        if not _consistent(cv2.absdiff(aligned[area], second[area])):
            return None
        # Only the source and destination footprints may change independently.
        left, top = box[:2].astype(int)
        sx, sy = np.ceil(box[:2] + box[2:]).astype(int)
        background[top:sy, left:sx] = 0
        background[y-1:bottom+1, x-1:right+1] = 0
        proposal = deepcopy(item)
        proposal["box"] = [round(float(v), 4) for v in pos / scale] + list(item["box"][2:])
        output.append(proposal)
    if not _consistent(background):
        # A pan can move the background too. In that case every pixel must fit
        # one motion, including newly visible borders and all detected objects.
        common = np.median(shifts, axis=0)
        if not _consistent(cv2.absdiff(_align(first, common), second)):
            return None
    return output


def _propagate(previous, current, boxes, objects):
    """Estimate motion at up to the detector resolution and reject scene changes early."""
    # Interpolation creates artificial texture on small sources. Never upsample
    # a view before estimating displacement.
    if max(previous.shape[:2]) > SIDE:
        first, second = resize_view(previous), resize_view(current)
    else:
        first, second = previous, current
    if max(cv2.mean(cv2.absdiff(first, second))[:3]) > 25:
        return None
    a = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(second, cv2.COLOR_BGR2GRAY)
    h, w = a.shape
    bounds = boxes * np.float32([w, h, w, h])
    groups = []
    for rect in bounds:
        points = _corners(a, rect)
        if points is None:
            return None
        groups.append(points)
    tracked = _tracks(a, b, np.concatenate(groups))
    if tracked is None:
        return None
    offsets, valid = tracked
    shifts = []
    start = 0
    for rect, points in zip(bounds, groups, strict=True):
        end = start + len(points)
        shift = _shift(points, offsets[start:end], valid[start:end], rect)
        if shift is None:
            return None
        shifts.append(shift)
        start = end
    return _project(first, second, bounds, shifts, objects)


def transfer(previous_bgr, current_bgr, objects):
    """Return copied NanoDet proposals with normalized xywh, or None for full inference.

    The caller supplies one pair of same-shot uint8 BGR frames and detections
    from a real anchor, never another prediction. No tracker state crosses calls.
    """
    if not isinstance(objects, (list, tuple)) or not 1 <= len(objects) <= MAX_OBJECTS:
        return None
    for image in (previous_bgr, current_bgr):
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
            return None
        if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 32:
            return None
    if previous_bgr.shape != current_bgr.shape:
        return None
    boxes = [_box(item) for item in objects]
    if any(box is None for box in boxes):
        return None
    try:
        return _propagate(previous_bgr, current_bgr, np.stack(boxes), objects)
    except (cv2.error, ValueError, MemoryError):
        # The optimization never owns the detector's error or retry policy.
        return None
