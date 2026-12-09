"""Measure small spatial colour grids for routing optional visual checks."""

from collections import defaultdict, deque
import os


SPATIAL_COLOR_ENV = "VOICE_SPATIAL_COLOR_GRID"
GRID_SIDE = 4
FACE_GRID_SIDE = 8
FACE_PROBE_FRAMES = 3
FACE_TRACK_BUDGET = 48


def color_grid_enabled():
    """Allow like-for-like comparisons without altering the existing layer toggles."""
    return os.environ.get(SPATIAL_COLOR_ENV, "1").lower() not in {"0", "off"}


def lab_cells(bgr, side, mask=None):
    """Average L, a and b separately in each cell, keeping measured pixel coverage."""
    import cv2
    import numpy as np

    size = (side * 4, side * 4)
    pixels = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(pixels, cv2.COLOR_BGR2LAB).astype(np.float32)
    if mask is None:
        return cv2.resize(lab, (side, side), interpolation=cv2.INTER_AREA), None
    # Use the mask as a weight so border and unobserved pixels do not become black support.
    weights = cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    coverage = cv2.resize(weights, (side, side), interpolation=cv2.INTER_AREA)
    sums = cv2.resize(lab * weights[:, :, None], (side, side), interpolation=cv2.INTER_AREA)
    return sums / np.maximum(coverage[:, :, None], .01), coverage


def object_grid_metrics(first, second):
    """Describe the comparable cells, with lightness and chroma kept separate."""
    import numpy as np

    if first is None or second is None:
        return {}
    left, left_coverage = first
    right, right_coverage = second
    supported = (left_coverage >= .6) & (right_coverage >= .6)
    count = int(np.count_nonzero(supported))
    if count < 6:
        return {}
    change = right[supported] - left[supported]
    chroma = np.linalg.norm(change[:, 1:], axis=1)
    return {"chromaGridDistance": round(float(chroma.mean() / 361), 4),
            "gridLumaShift": round(float(abs(np.median(change[:, 0]))) / 255, 4),
            "colorGridCells": count}


def grid_color_conflict(match):
    """Reject only substantial colour disagreement with ample spatial support."""
    chroma, light, cells = (match.get(key) for key in
                            ("chromaGridDistance", "gridLumaShift", "colorGridCells"))
    return (type(chroma) in (int, float) and type(light) in (int, float) and type(cells) is int
            and .13 <= chroma <= 1 and 0 <= light <= .055 and 8 <= cells <= 16)


def clipped_face_cells(gray):
    """Count near-black or saturated patches rather than scoring natural skin colour."""
    import cv2
    import numpy as np

    clipped = ((gray <= 12) | (gray >= 244)).astype(np.float32)
    cells = cv2.resize(clipped, (GRID_SIDE, GRID_SIDE), interpolation=cv2.INTER_AREA)
    return int(np.count_nonzero(cells >= .70))


def local_chroma_mask(previous, current, threshold, difference):
    """Find weak but coherent local chroma changes without booking a model run."""
    import cv2
    import numpy as np

    # The ordinary scan already measured these differences. Flat pairs take the fast path.
    if cv2.minMaxLoc(difference.reshape(-1))[1] < 7:
        return None
    side = 80
    before = cv2.resize(previous, (side, side), interpolation=cv2.INTER_AREA)
    after = cv2.resize(current, (side, side), interpolation=cv2.INTER_AREA)
    delta = after.astype(np.float32) - before
    common = np.median(delta.reshape(-1, 3), axis=0)
    if max(abs(common)) >= min(18, threshold):
        return None
    delta -= common
    strength = delta.max(axis=2) - delta.min(axis=2)
    support = strength >= max(9, .52 * threshold)
    count = int(np.count_nonzero(support))
    if not 4 <= count <= .09 * support.size:
        return None
    # Keep small connected colour patches, not isolated codec noise.
    quiet = cv2.erode((~support).astype(np.uint8) * 255, np.ones((2, 2), np.uint8))
    return cv2.resize(quiet, (current.shape[1], current.shape[0]), interpolation=cv2.INTER_NEAREST)


def face_grid_changes(before, after):
    """Isolate lower/upper face changes after suppressing broad light and colour shifts."""
    import numpy as np

    change = after - before
    interior = change[1:-1, 1:-1]
    common = np.median(interior.reshape(-1, 3), axis=0)
    if abs(common[0]) >= 20 or np.linalg.norm(common[1:]) >= 12:
        return False, False
    localized = interior - common
    strength = np.maximum(np.abs(localized[:, :, 0]), np.linalg.norm(localized[:, :, 1:], axis=-1))
    if np.count_nonzero(strength >= 12) > .48 * strength.size:
        return False, False
    upper = strength[:3, 1:-1]
    lower = strength[3:, 1:-1]
    upper_motion = bool(np.count_nonzero(upper >= 13) >= 2)
    lower_motion = bool(np.count_nonzero(lower >= 13) >= 2 and lower.mean() > 1.25 * upper.mean() + 2)
    return upper_motion, lower_motion


class FaceColorSampler:
    """Keep a short grid history per measured track and bounded mouth-change times."""

    def __init__(self):
        self.enabled = color_grid_enabled()
        self.previous = {}
        self.mouth = defaultdict(lambda: deque(maxlen=96))
        self.checked = 0

    def observe(self, frame_number, frame, detection, track):
        """Compare close source samples; ignore bad crops, large translations and scale jumps."""
        if not self.enabled or len(detection) < 15 or min(detection[2:4]) < 32 or detection[-1] < .85:
            return False
        prior = self.previous.get(track)
        if prior is None and len(self.previous) >= FACE_TRACK_BUDGET:
            return False
        if prior is not None and frame_number - prior[0] < FACE_PROBE_FRAMES:
            return False
        from voice_studio.vision.face_color_alignment import color_face_crop

        crop = color_face_crop(frame, detection)
        if crop is None:
            return False
        grid, _ = lab_cells(crop, FACE_GRID_SIDE)
        self.checked += 1
        x, y, w, h = map(float, detection[:4])
        place = x + w / 2, y + h / 2, w, h
        self.previous[track] = (frame_number, place, grid)
        if prior is None or frame_number - prior[0] > 6:
            return False
        a, b, pw, ph = prior[1]
        if max(abs(a - place[0]) / w, abs(b - place[1]) / h) > .18 or not .84 <= w / pw <= 1.19:
            return False
        upper, lower = face_grid_changes(prior[2], grid)
        if lower:
            self.mouth[track].append(frame_number)
        return upper or lower
