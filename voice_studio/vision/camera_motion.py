"""Estimate shot-local apparent camera motion from sparse background matches."""

from math import atan2, degrees, hypot, isfinite

import cv2
import numpy as np

MAX_FRAME_SIDE = 384
MIN_STEP_MS = 160
MAX_STEP_MS = 1150
MIN_MATCHES = 12
GRID = 4
LEGACY_ROLL_LIMIT_DEG = 1.25
ENHANCED_ROLL_LIMIT_DEG = 12
MASK_DILATION = np.ones((5, 5), dtype=np.uint8)


def fitting_buffer(buffer, shape):
    """Return an existing byte buffer or allocate once for a new raster size."""
    return buffer if buffer is not None and buffer.shape == shape else np.empty(shape, dtype=np.uint8)


class CameraScratch:
    """Own two retained views and shared intermediates for one motion worker."""

    def __init__(self):
        """Keep the oldest prepared view intact while the next one is filled."""
        self.views = [(None, None), (None, None)]
        self.source_gray = None
        self.source_mask = None
        self.resized_mask = None

    def _source_buffer(self, shape):
        """Use a lane-local full-resolution buffer when sharing is unavailable."""
        self.source_gray = fitting_buffer(self.source_gray, shape)
        return self.source_gray

    def prepare(self, image, foreground, size, resize, slot):
        """Write grayscale and foreground exclusion to one selected output slot."""
        shape = size[1], size[0]
        gray, allowed = (fitting_buffer(buffer, shape) for buffer in self.views[slot])
        self.views[slot] = gray, allowed
        if resize:
            from voice_studio.vision.frame_pool import gray_lease

            # The output slot outlives the shared source, which is needed only by resize.
            with gray_lease(image, cv2, self._source_buffer) as source:
                cv2.resize(source, size, dst=gray, interpolation=cv2.INTER_AREA)
        else:
            cv2.cvtColor(image, cv2.COLOR_BGR2GRAY, dst=gray)
        if foreground is None:
            allowed.fill(255)
        else:
            self.source_mask = fitting_buffer(self.source_mask, image.shape[:2])
            if foreground.dtype == np.uint8:
                cv2.compare(foreground, 0, cv2.CMP_NE, dst=self.source_mask)
            else:
                np.not_equal(foreground, 0, out=self.source_mask)
                np.multiply(self.source_mask, 255, out=self.source_mask)
            excluded = self.source_mask
            if resize:
                self.resized_mask = fitting_buffer(self.resized_mask, shape)
                cv2.resize(excluded, size, dst=self.resized_mask, interpolation=cv2.INTER_AREA)
                excluded = self.resized_mask
            cv2.dilate(excluded, MASK_DILATION, dst=excluded)
            cv2.compare(excluded, 0, cv2.CMP_EQ, dst=allowed)
        return gray, allowed


def prepare_frame(image, faces, foreground=None, *, scratch=None, slot=0):
    """Downsample a BGR frame and exclude foreground regions from tracking."""
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
        return None
    height, width = image.shape[:2]
    if not height or not width:
        return None
    if foreground is not None and (
        not isinstance(foreground, np.ndarray) or foreground.shape != (height, width)
    ):
        return None
    ratio = min(1, MAX_FRAME_SIDE / max(height, width))
    size = (round(width * ratio), round(height * ratio))
    if min(size) < 64:
        return None
    if scratch is not None and image.dtype == np.uint8:
        gray, allowed = scratch.prepare(image, foreground, size, ratio < 1, slot)
    else:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if ratio < 1:
            gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        allowed = np.full(gray.shape, 255, dtype=np.uint8)
        if foreground is not None:
            excluded = (foreground != 0).astype(np.uint8) * 255
            if ratio < 1:
                excluded = cv2.resize(excluded, size, interpolation=cv2.INTER_AREA)
            excluded = cv2.dilate(excluded, MASK_DILATION)
            allowed[excluded != 0] = 0
    width, height = size
    for x, y, w, h in faces:
        left = max(0, int((x - 0.65 * w) * width))
        right = min(width, int((x + 1.65 * w) * width))
        top = max(0, int((y - 0.4 * h) * height))
        bottom = min(height, int((y + 4.0 * h) * height))
        if left < right and top < bottom:
            allowed[top:bottom, left:right] = 0
    return gray, allowed


def background_points(gray, allowed):
    """Cap corner votes per outer cell so a single textured area cannot dominate."""
    height, width = gray.shape
    found = []
    for row in range(GRID):
        for column in range(GRID):
            if 0 < row < GRID - 1 and 0 < column < GRID - 1:
                continue
            top, bottom = row * height // GRID, (row + 1) * height // GRID
            left, right = column * width // GRID, (column + 1) * width // GRID
            points = cv2.goodFeaturesToTrack(
                gray[top:bottom, left:right], maxCorners=14, qualityLevel=.015,
                minDistance=7, mask=allowed[top:bottom, left:right], blockSize=5,
            )
            if points is not None:
                found.append(points + np.array([left, top], dtype=np.float32))
    if found:
        return np.concatenate(found)
    return np.empty((0, 1, 2), dtype=np.float32)


def match_background(first, second):
    """Reject out-of-frame, masked and non-reciprocal corner tracks."""
    gray, allowed = first
    target, target_mask = second
    if gray.shape != target.shape:
        return None
    points = background_points(gray, allowed)
    if len(points) < MIN_MATCHES:
        return None
    options = {"winSize": (21, 21), "maxLevel": 3}
    predicted, status, error = cv2.calcOpticalFlowPyrLK(gray, target, points, None, **options)
    if predicted is None or status is None or error is None:
        return None
    height, width = target.shape
    destination = predicted.reshape(-1, 2)
    x, y = destination.T
    valid = (status.ravel() != 0) & (error.ravel() <= 26)
    valid &= (x >= 1) & (x < width - 1) & (y >= 1) & (y < height - 1)
    origin, predicted = points[valid], predicted[valid]
    pixels = predicted.reshape(-1, 2).astype(np.int32)
    unmasked = target_mask[pixels[:, 1], pixels[:, 0]] != 0
    origin, predicted = origin[unmasked], predicted[unmasked]
    if len(origin) < MIN_MATCHES:
        return None
    backward, status, _ = cv2.calcOpticalFlowPyrLK(target, gray, predicted, None, **options)
    if backward is None or status is None:
        return None
    valid = (status.ravel() != 0) & (np.linalg.norm(backward[:, 0] - origin[:, 0], axis=1) <= 1.3)
    if np.count_nonzero(valid) < MIN_MATCHES:
        return None
    return origin[valid, 0], predicted[valid, 0], len(points)


def spatial_support(points, width, height):
    """Require matches spread across several outer regions and both image axes."""
    x, y = (points / (width, height)).T
    cells = set(zip((x * GRID).astype(int), (y * GRID).astype(int)))
    sides = sum((np.any(x < .25), np.any(x > .75), np.any(y < .25), np.any(y > .75)))
    if len(cells) < 5 or sides < 3 or np.ptp(x) < .50 or np.ptp(y) < .45:
        return 0.
    return min(1., len(cells) / 9.)


def has_competing_motion(origin, target, affine, width, height):
    """Reject a global estimate when multiple regions support a different local motion."""
    residual = target - (origin @ affine[:, :2].T + affine[:, 2])
    grid_coordinates = (origin * [GRID / width, GRID / height]).astype(int)
    cells = grid_coordinates[:, 1] * GRID + grid_coordinates[:, 0]
    competing_cells = 0
    for cell in np.unique(cells):
        offsets = residual[cells == cell]
        if len(offsets) < 4:
            continue
        center = np.median(offsets, axis=0)
        if np.linalg.norm(center) <= 2.25:
            continue
        # A coherent offset is evidence for a second motion, unlike isolated LK errors.
        nearby = np.linalg.norm(offsets - center, axis=1) <= 1.2
        if np.mean(nearby) >= .7:
            competing_cells += 1
            if competing_cells >= 2:
                return True
    return False


def fit_similarity(first, second, roll_limit, *, check_local_motion=False):
    """Fit a bounded similarity transform to spatially distributed reciprocal tracks."""
    matches = match_background(first, second)
    if matches is None:
        return None
    return fit_background_matches(matches, first[0].shape, roll_limit, check_local_motion=check_local_motion)


def fit_background_matches(matches, shape, roll_limit, *, check_local_motion=False):
    """Apply the camera fit and its spatial acceptance rules to prepared pixel matches."""
    origin, target, candidates = matches
    if len(origin) < MIN_MATCHES:
        return None
    affine, inliers = cv2.estimateAffinePartial2D(
        origin, target, method=cv2.RANSAC, ransacReprojThreshold=1.8, maxIters=150,
    )
    if affine is None or inliers is None or not np.isfinite(affine).all():
        return None
    accepted = inliers.ravel().astype(bool)
    count = np.count_nonzero(accepted)
    if count < MIN_MATCHES or count / len(origin) < .70 or count / candidates < .28:
        return None
    height, width = shape
    spread = spatial_support(origin[accepted], width, height)
    if not spread:
        return None
    if check_local_motion and has_competing_motion(origin, target, affine, width, height):
        return None
    scale = hypot(affine[0, 0], affine[1, 0])
    rotation = degrees(atan2(affine[1, 0], affine[0, 0]))
    shift = (affine[:, :2] @ [.5 * width, .5 * height] + affine[:, 2]) / [width, height] - .5
    dx, dy = shift
    if not .82 <= scale <= 1.18 or abs(rotation) > roll_limit or max(abs(dx), abs(dy)) > .20:
        return None
    confidence = min(1., (.65 * count / len(origin) + .35 * count / candidates) * (.6 + .4 * spread))
    motion = {
        "horizontal": "left" if dx > .005 else "right" if dx < -.005 else "still",
        "vertical": "up" if dy > .005 else "down" if dy < -.005 else "still",
        "zoom": "in" if scale > 1.010 else "out" if scale < .990 else "still",
        "shiftX": round(float(dx), 6), "shiftY": round(float(dy), 6),
        "scale": round(scale, 6), "confidence": round(float(confidence), 3),
    }
    return motion, affine, rotation, int(count)


def estimate_transform(first, second):
    """Preserve the small-roll transform used by frame changes and object tracking."""
    fit = fit_similarity(first, second, LEGACY_ROLL_LIMIT_DEG)
    return fit[0] if fit else None


def verified_vanishing_points(geometry, width, height):
    """Convert strongly supported normalized points, including off-screen ones, to pixels."""
    if not isinstance(geometry, dict):
        return []
    rows = geometry.get("vanishingPoints", ())
    if not isinstance(rows, (list, tuple)):
        return []
    points = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        fields = [row.get(key) for key in ("x", "y", "support", "confidence")]
        if not all(isinstance(value, (float, int)) and isfinite(value) for value in fields):
            continue
        x, y, support, confidence = fields
        if support >= 4 and confidence >= .3:
            points.append(np.array([x * width, y * height]))
            if len(points) == 4:
                break
    return points


def compare_perspective(first, second, affine, roll, width, height):
    """Cross-check roll using pairs of independently measured vanishing points."""
    source_points = verified_vanishing_points(first, width, height)
    target_points = verified_vanishing_points(second, width, height)
    if len(source_points) < 2 or len(target_points) < 2:
        return None
    side = max(width, height)
    candidates = []
    for source_index, origin in enumerate(source_points):
        predicted = affine[:, :2] @ origin + affine[:, 2]
        for target_index, destination in enumerate(target_points):
            error = float(np.linalg.norm(predicted - destination))
            if error <= .08 * side:
                candidates.append((error, source_index, target_index))
    best = None
    for first_error, first_source, first_target in candidates:
        for second_error, second_source, second_target in candidates:
            if first_source >= second_source or first_target == second_target:
                continue
            error = first_error + second_error
            if best is not None and error >= best[0]:
                continue
            origin = source_points[second_source] - source_points[first_source]
            target = target_points[second_target] - target_points[first_target]
            if min(np.linalg.norm(origin), np.linalg.norm(target)) >= .35 * side:
                best = error, origin, target
    if best is None:
        return None
    _, origin, target = best
    rotation = degrees(atan2(target[1], target[0]) - atan2(origin[1], origin[0]))
    rotation = (rotation + 180) % 360 - 180
    return {
        "support": 2, "rollDeg": round(rotation, 3),
        "agrees": abs(rotation - roll) <= 1.5,
    }


def estimate_prepared_motion(first, second, previous_geometry, current_geometry):
    """Report apparent rotation when the same shot offers enough visual support."""
    fit = fit_similarity(first, second, ENHANCED_ROLL_LIMIT_DEG, check_local_motion=True)
    if fit is None:
        return {"status": "insufficient"}
    motion, affine, roll, support = fit
    motion.update(status="ok", rollDeg=round(roll, 3), support=support, basis="background-features")
    height, width = first[0].shape
    perspective = compare_perspective(previous_geometry, current_geometry, affine, roll, width, height)
    if perspective is not None:
        motion["perspective"] = perspective
        if perspective["agrees"]:
            motion["basis"] = "background-features+perspective"
            motion["confidence"] = round(min(1., motion["confidence"] + .05), 3)
    return motion


def estimate_camera_motion(
    previous, current, *, previous_geometry=None, current_geometry=None,
    previous_mask=None, current_mask=None, scratch=None,
):
    """Measure apparent motion between BGR frames of the same shot.

    Positive roll is clockwise, shifts are fractions of width and height, and
    nonzero foreground mask pixels are excluded. Weak evidence returns insufficient.
    """
    try:
        first = prepare_frame(previous, (), previous_mask, scratch=scratch, slot=0)
        second = prepare_frame(current, (), current_mask, scratch=scratch, slot=1)
        if first is not None and second is not None:
            return estimate_prepared_motion(first, second, previous_geometry, current_geometry)
    except cv2.error:
        pass
    return {"status": "insufficient"}


class CameraMotion:
    """Track at most one downsampled anchor and emit disjoint intervals within a shot."""

    def __init__(self, *, estimate_roll=False):
        """Use the wider rotation model only for explicitly enabled geometry analysis."""
        self.estimate_roll = estimate_roll
        self.previous = None
        self.scratch = CameraScratch()
        self.slot = 0
        self.intervals = []

    def add(self, image, sample, *, geometry=None, mask=None):
        """Measure between nearby anchors and omit cuts, gaps and unsupported pairs."""
        shot, stamp = sample["shot"], sample["timeMs"]
        previous = self.previous
        if previous and shot == previous[0] and stamp - previous[1] < MIN_STEP_MS:
            return
        current = prepare_frame(image, sample.get("faces", ()), mask, scratch=self.scratch, slot=self.slot)
        self.slot = 1 - self.slot
        self.previous = (shot, stamp, current, geometry)
        if not current or not previous or not previous[2] or shot != previous[0]:
            return
        start = previous[1]
        if stamp - start > MAX_STEP_MS:
            return
        try:
            if self.estimate_roll:
                motion = estimate_prepared_motion(previous[2], current, previous[3], geometry)
                if motion["status"] != "ok":
                    return
            else:
                motion = estimate_transform(previous[2], current)
        except cv2.error:
            return
        if motion:
            self.intervals.append({"startMs": start, "endMs": stamp, **motion})
