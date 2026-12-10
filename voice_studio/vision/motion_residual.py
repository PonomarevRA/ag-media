"""Measure changes in an aligned raster after global exposure correction."""

from dataclasses import dataclass
from math import ceil

import cv2
import numpy as np


MIN_VALID_FRACTION = .10
MIN_SAMPLES = 24
MAX_FIT_SAMPLES = 4096
LUMA_FLOOR = 10.
CHROMA_FLOOR = 12.


@dataclass(frozen=True)
class Residual:
    """A local 0/255 mask plus bounded diagnostics on the aligned pixel clock.

    Gain and bias map the previous frame's brightness into the current frame.
    Thresholds use 8-bit channel levels. Fractions use the full frame for valid
    coverage and valid pixels for the detected change.
    """

    mask: np.ndarray
    gain: float
    bias: float
    threshold: float
    valid_fraction: float
    changed_fraction: float
    status: str
    chroma_threshold: float = CHROMA_FLOOR


class ResidualScratch:
    """Own the raster-size working arrays for one pairwise measurement pass."""

    def __init__(self, shape):
        """Allocate the output mask and defer intermediate rasters until a valid pair."""
        self.pixels = np.empty(shape, dtype=np.uint8)
        self.ready = False

    def prepare(self):
        """Allocate intermediates once after the first pair with enough coverage."""
        if self.ready:
            return
        shape = self.pixels.shape
        self.corrected = np.empty((*shape, 3), dtype=np.uint8)
        self.before = np.empty_like(self.corrected)
        self.after = np.empty_like(self.corrected)
        self.difference = np.empty((*shape, 3), dtype=np.int16)
        self.coherent_chroma = np.empty((*shape, 2), dtype=np.int16)
        self.excluded = np.empty(shape, dtype=bool)
        self.channel = np.empty(shape, dtype=np.int16)
        self.channel_change = np.empty(shape, dtype=np.uint8)
        self.support = np.empty(shape, dtype=np.uint8)
        self.neighbors = np.empty(shape, dtype=np.uint16)
        self.ready = True


def _validate_frames(previous, current, valid):
    """Reject mismatched or unsupported image and mask representations."""
    if (previous.ndim != 3 or previous.shape[-1] != 3 or not previous.size
            or previous.shape != current.shape
            or previous.dtype != np.uint8 or current.dtype != np.uint8):
        raise ValueError("Residual measurement requires equal nonempty uint8 BGR frames.")
    if valid is not None and (valid.shape != previous.shape[:2]
                              or valid.dtype not in (np.dtype(bool), np.dtype(np.uint8))):
        raise ValueError("Residual validity must be a matching bool or uint8 mask.")


def _sample_pixels(previous, current, valid):
    """Collect a bounded spatial grid for robust global estimates."""
    height, width = previous.shape[:2]
    stride = max(1, int(np.ceil(np.sqrt(height * width / MAX_FIT_SAMPLES))))
    previous_samples = previous[::stride, ::stride].reshape(-1, 3)
    current_samples = current[::stride, ::stride].reshape(-1, 3)
    if valid is not None:
        included = valid[::stride, ::stride].astype(bool).ravel()
        previous_samples = previous_samples[included]
        current_samples = current_samples[included]
    return previous_samples, current_samples


def _fit_exposure(previous, current):
    """Estimate one gain and offset from paired lower and upper luma groups."""
    previous_luma = cv2.cvtColor(previous[:, None], cv2.COLOR_BGR2GRAY).ravel()
    current_luma = cv2.cvtColor(current[:, None], cv2.COLOR_BGR2GRAY).ravel()
    unsaturated = ((previous.min(axis=1) > 4) & (current.min(axis=1) > 4)
                   & (previous.max(axis=1) < 249) & (current.max(axis=1) < 249))
    if np.count_nonzero(unsaturated) >= MIN_SAMPLES:
        previous_luma = previous_luma[unsaturated]
        current_luma = current_luma[unsaturated]

    light = previous_luma.astype(np.float32)
    observed = current_luma.astype(np.float32)
    lower, upper = np.percentile(light, (35, 65))
    dark = light <= lower
    bright = light >= upper
    light_span = np.median(light[bright]) - np.median(light[dark])
    gain = 1.
    if light_span >= 18.:
        observed_span = np.median(observed[bright]) - np.median(observed[dark])
        gain = float(np.clip(observed_span / light_span, .6, 1.7))
    bias = float(np.clip(np.median(observed - gain * light), -96., 96.))
    return gain, bias


def _aligned_difference(previous, current, gain, bias, scratch=None):
    """Clip the corrected BGR values as the camera does, then separate luma and chroma."""
    corrected = cv2.addWeighted(previous, gain, previous, 0, bias,
                                dst=None if scratch is None else scratch.corrected)
    before = cv2.cvtColor(corrected, cv2.COLOR_BGR2YCrCb, dst=None if scratch is None else scratch.before)
    after = cv2.cvtColor(current, cv2.COLOR_BGR2YCrCb, dst=None if scratch is None else scratch.after)
    return cv2.subtract(after, before, dtype=cv2.CV_16S,
                        dst=None if scratch is None else scratch.difference)


def _channel_baseline(samples):
    """Remove median chroma shifts and raise thresholds only within capped noise limits."""
    shifts = np.median(samples, axis=0)
    shifts[0] = 0.
    amplitude = np.abs(samples - shifts)
    typical = np.median(amplitude, axis=0)
    luma = float(np.clip(4. * typical[0], LUMA_FLOOR, 24.))
    chroma = float(np.clip(4. * max(typical[1:]), CHROMA_FLOOR, 24.))
    return np.rint(shifts).astype(np.int16), luma, chroma


def _supported_mask(difference, shifts, luma, chroma, valid, scratch):
    """Keep candidate pixels with at least one neighboring change in valid image space."""
    difference -= shifts
    # Chroma subsampling can place opposite-signed errors around sharp edges.
    chroma_delta = difference[:, :, 1:]
    if valid is not None:
        np.equal(valid, 0, out=scratch.excluded)
        chroma_delta[scratch.excluded] = 0
    cv2.blur(chroma_delta, (3, 3), dst=scratch.coherent_chroma)
    np.abs(scratch.coherent_chroma, out=scratch.coherent_chroma)
    np.abs(difference, out=difference)
    pixels = scratch.pixels
    # Comparing integral channels against a rounded-up threshold preserves >= semantics.
    cv2.extractChannel(difference, 0, dst=scratch.channel)
    cv2.compare(scratch.channel, ceil(luma), cv2.CMP_GE, dst=pixels)
    for channel in range(2):
        cv2.extractChannel(difference, channel + 1, dst=scratch.channel)
        cv2.compare(scratch.channel, ceil(chroma), cv2.CMP_GE, dst=scratch.channel_change)
        cv2.extractChannel(scratch.coherent_chroma, channel, dst=scratch.channel)
        cv2.compare(scratch.channel, ceil(.65 * chroma), cv2.CMP_GE, dst=scratch.support)
        cv2.bitwise_and(scratch.channel_change, scratch.support, dst=scratch.channel_change)
        cv2.bitwise_or(pixels, scratch.channel_change, dst=pixels)
    if valid is not None:
        pixels[scratch.excluded] = 0

    # The working mask is 0 or 255, so two neighboring pixels contribute 510.
    cv2.boxFilter(pixels, cv2.CV_16U, (3, 3), dst=scratch.neighbors,
                  normalize=False, borderType=cv2.BORDER_CONSTANT)
    cv2.compare(scratch.neighbors, 510, cv2.CMP_GE, dst=scratch.support)
    cv2.bitwise_and(pixels, scratch.support, dst=pixels)
    return pixels


def measure_residual(previous_bgr, current_bgr, valid=None, *, scratch=None):
    """Separate widespread exposure changes from spatially supported local changes.

    Inputs share an aligned clock and identical BGR shapes. Zeroes in the
    optional mask exclude warped borders or other unavailable pixels. The
    unreliable status means coverage or sample count failed to support a measurement.
    A supplied scratch lends its mask until the next call using that same scratch.
    """
    _validate_frames(previous_bgr, current_bgr, valid)
    shape = previous_bgr.shape[:2]
    if scratch is None:
        scratch = ResidualScratch(shape)
    elif scratch.pixels.shape != shape:
        raise ValueError("Residual scratch requires the configured BGR shape")
    area = shape[0] * shape[1]
    valid_pixels = area if valid is None else int(np.count_nonzero(valid))
    fraction = valid_pixels / area
    previous_samples, current_samples = _sample_pixels(previous_bgr, current_bgr, valid)
    if fraction < MIN_VALID_FRACTION or len(previous_samples) < MIN_SAMPLES:
        scratch.pixels.fill(0)
        return Residual(scratch.pixels, 1., 0., LUMA_FLOOR, fraction, 0., "unreliable")

    gain, bias = _fit_exposure(previous_samples, current_samples)
    scratch.prepare()
    difference = _aligned_difference(previous_bgr, current_bgr, gain, bias, scratch)
    previous_sample_raster = previous_samples.reshape(-1, 1, 3)
    current_sample_raster = current_samples.reshape(-1, 1, 3)
    sampled_difference = _aligned_difference(previous_sample_raster, current_sample_raster, gain, bias)
    shifts, luma, chroma = _channel_baseline(sampled_difference.reshape(-1, 3))
    mask = _supported_mask(difference, shifts, luma, chroma, valid, scratch)
    return Residual(mask, gain, bias, luma, fraction, cv2.countNonZero(mask) / valid_pixels, "measured", chroma)
