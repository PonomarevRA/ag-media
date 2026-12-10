"""Register small grayscale video frames and verify shared scene structure."""

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from voice_studio.vision.camera_motion import ENHANCED_ROLL_LIMIT_DEG, fit_similarity

MIN_FRAME_SIDE = 64
MAX_SHIFT_FRACTION = .20
MIN_PHASE_RESPONSE = .25
TILE_ROWS = 3
TILE_COLUMNS = 4
_BORDER_GUARD = np.ones((5, 5), dtype=np.uint8)


@dataclass(frozen=True)
class Registration:
    """Apparent earlier-to-later pixel transform and count of agreeing gradient tiles."""

    matrix: np.ndarray | None
    method: str
    confidence: float
    support: int
    status: str


_UNRELIABLE = Registration(None, "none", 0., 0, "unreliable")


@lru_cache(maxsize=4)
def _hann_window(width, height):
    """Cache the phase window for repeat frame pairs of the same resolution."""
    return cv2.createHanningWindow((width, height), cv2.CV_32F)


@lru_cache(maxsize=4)
def _complete_mask(shape):
    """Share a read-only unmasked image for the current raster across frame pairs."""
    mask = np.full(shape, 255, dtype=np.uint8)
    mask.flags.writeable = False
    return mask


class RegistrationScratch:
    """Own grayscale warp and gradient work arrays for successive frame pairs."""

    def __init__(self, shape):
        """Allocate one set of verification arrays for this raster size."""
        self.aligned = np.empty(shape, dtype=np.uint8)
        self.mask = np.empty(shape, dtype=np.uint8)
        self.previous_dx = np.empty(shape, dtype=np.float32)
        self.previous_dy = np.empty(shape, dtype=np.float32)
        self.current_dx = np.empty(shape, dtype=np.float32)
        self.current_dy = np.empty(shape, dtype=np.float32)
        self.phase_inputs = None

    def phase(self, previous, current):
        """Fill float input arrays before each phase estimate, allocating on first use."""
        if self.phase_inputs is None:
            self.phase_inputs = (np.empty(self.mask.shape, np.float32),
                                 np.empty(self.mask.shape, np.float32))
        first, second = self.phase_inputs
        np.copyto(first, previous)
        np.copyto(second, current)
        return first, second


def _translation(previous, current, scratch=None):
    """Estimate a bounded translation using normalized cross-power phase."""
    height, width = previous.shape
    window = _hann_window(width, height)
    first, second = ((np.float32(previous), np.float32(current))
                     if scratch is None else scratch.phase(previous, current))
    delta, response = cv2.phaseCorrelate(first, second, window)
    dx, dy = delta
    if (not np.isfinite((dx, dy, response)).all()
            or response < MIN_PHASE_RESPONSE
            or abs(dx) > width * MAX_SHIFT_FRACTION
            or abs(dy) > height * MAX_SHIFT_FRACTION):
        return None
    matrix = np.array(((1., 0., dx), (0., 1., dy)), dtype=np.float32)
    return matrix, min(1., float(response))


def _edge_tiles(previous, current, matrix, scratch):
    """Measure signed gradient agreement in distributed tiles of the common crop."""
    height, width = current.shape
    dimensions = width, height
    cv2.warpAffine(previous, matrix, dimensions, dst=scratch.aligned)
    cv2.warpAffine(_complete_mask(previous.shape), matrix, dimensions, dst=scratch.mask)
    # Both gradient components need a complete neighborhood inside the warped image.
    cv2.erode(scratch.mask, _BORDER_GUARD, dst=scratch.mask, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    cv2.Sobel(scratch.aligned, cv2.CV_32F, 1, 0, dst=scratch.previous_dx)
    cv2.Sobel(scratch.aligned, cv2.CV_32F, 0, 1, dst=scratch.previous_dy)
    cv2.Sobel(current, cv2.CV_32F, 1, 0, dst=scratch.current_dx)
    cv2.Sobel(current, cv2.CV_32F, 0, 1, dst=scratch.current_dy)

    available = 0
    agreeing = []
    for row in range(TILE_ROWS):
        top, bottom = row * height // TILE_ROWS, (row + 1) * height // TILE_ROWS
        for column in range(TILE_COLUMNS):
            x1, x2 = column * width // TILE_COLUMNS, (column + 1) * width // TILE_COLUMNS
            area = np.s_[top:bottom:2, x1:x2:2]
            valid = scratch.mask[area] == 255
            count = int(np.count_nonzero(valid))
            if count < .6 * valid.size:
                continue
            first = scratch.previous_dx[area][valid], scratch.previous_dy[area][valid]
            second = scratch.current_dx[area][valid], scratch.current_dy[area][valid]
            power = [sum(float(vector @ vector) for vector in group) for group in (first, second)]
            if min(power) < count * 144.:
                continue
            available += 1
            dot = sum(float(a @ b) for a, b in zip(first, second, strict=True))
            if dot >= .63 * np.sqrt(power[0] * power[1]):
                agreeing.append((row, column))
    if available < 5 or len(agreeing) < max(5, .65 * available):
        return None
    rows, columns = zip(*agreeing, strict=True)
    if len(set(rows)) < 2 or len(set(columns)) < 3:
        return None
    return len(agreeing)


def register_frames(previous_gray, current_gray, *, scratch=None):
    """Return a verified pixel-space similarity transform for two uint8 gray frames.

    Valid frames smaller than 64 pixels on either side abstain. Frames must
    have matching shapes. Callers may supply a scratch object for this raster
    size and reuse it between pairs in the same measurement pass.
    """
    if (previous_gray.ndim != 2 or current_gray.ndim != 2
            or previous_gray.dtype != np.uint8 or current_gray.dtype != np.uint8
            or previous_gray.shape != current_gray.shape):
        raise ValueError("Registration requires same-size uint8 grayscale frames")
    if min(previous_gray.shape) < MIN_FRAME_SIDE:
        return _UNRELIABLE
    if scratch is not None and scratch.mask.shape != previous_gray.shape:
        raise ValueError("Registration scratch requires the configured grayscale shape")
    allowed = _complete_mask(previous_gray.shape)
    fit = fit_similarity((previous_gray, allowed), (current_gray, allowed), ENHANCED_ROLL_LIMIT_DEG)
    if fit is not None:
        motion, affine, _, _ = fit
        matrix = affine.astype(np.float32)
        if scratch is None:
            scratch = RegistrationScratch(previous_gray.shape)
        tiles = _edge_tiles(previous_gray, current_gray, matrix, scratch)
        if tiles is not None:
            return Registration(matrix, "lk-ransac", motion["confidence"], tiles, "aligned")

    translation = _translation(previous_gray, current_gray, scratch)
    if translation is not None:
        matrix, response = translation
        if scratch is None:
            scratch = RegistrationScratch(previous_gray.shape)
        tiles = _edge_tiles(previous_gray, current_gray, matrix, scratch)
        if tiles is not None:
            return Registration(matrix, "phase-correlation", response, tiles, "aligned")
    return _UNRELIABLE
