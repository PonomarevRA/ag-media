"""Measure and condition pixels for recognition while leaving source images intact."""

import cv2
import numpy as np


MEASURE_SIDE = 320
SHADOW_LEVEL = 64
TILE_COUNT = 4


def _sample_image(image):
    """Validate uint8 BGR or gray input and measure on a bounded image grid."""
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
            or not (image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 3))
            or min(image.shape[:2]) == 0):
        raise ValueError("Recognition photometry requires a nonempty uint8 gray or BGR image.")
    height, width = image.shape[:2]
    scale = min(1., MEASURE_SIDE / max(height, width))
    if scale == 1.:
        return image
    return cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                      interpolation=cv2.INTER_AREA)


def _shadow_tiles(luma):
    """Locate dark regions with structure, excluding matte black borders."""
    height, width = luma.shape
    if min(height, width) < 32:
        return []
    tiles = []
    for row in range(TILE_COUNT):
        top, bottom = row * height // TILE_COUNT, (row + 1) * height // TILE_COUNT
        for column in range(TILE_COUNT):
            left, right = column * width // TILE_COUNT, (column + 1) * width // TILE_COUNT
            low, median, high = np.percentile(luma[top:bottom, left:right], (10, 50, 90))
            if 18 <= median < 76 and 12 <= high - low and high <= 125:
                tiles.append([round(value, 4) for value in
                              (left / width, top / height, (right - left) / width, (bottom - top) / height)])
    return tiles


def _metrics(image):
    """Measure brightness in 8-bit luma codes and saturation as a unit fraction."""
    sample = _sample_image(image)
    luma = sample if sample.ndim == 2 else cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
    # Measuring the active image prevents matte borders and empty pixels from forcing an exposure lift.
    active = luma >= 10
    values = luma[active] if np.count_nonzero(active) >= luma.size * .15 else luma.ravel()
    low, median, high = np.percentile(values, (10, 50, 90))
    saturation = saturation_high = 0.
    if sample.ndim == 3 and active.any():
        channels = cv2.cvtColor(sample, cv2.COLOR_BGR2HSV)
        colors = channels[:, :, 1][active]
        saturation = float(np.mean(colors)) / 255.
        saturation_high = float(np.percentile(colors, 90)) / 255.
    # A median filter removes isolated sensor noise before we judge recoverable structure.
    smooth = cv2.medianBlur(luma, 3)
    detail_low, detail_high = np.percentile(smooth[active], (3, 97)) if active.any() else (0., 0.)
    detail_span = float(detail_high - detail_low)
    return {
        "lumaP10": round(float(low), 1),
        "lumaP50": round(float(median), 1),
        "lumaP90": round(float(high), 1),
        "contrast": round(float(high - low), 1),
        "detailContrast": round(detail_span, 1),
        "saturation": round(saturation, 3),
        "shadowFraction": round(float(np.mean(luma < SHADOW_LEVEL)), 3),
        "shadowTiles": _shadow_tiles(smooth),
    }, detail_high, saturation_high


def measure_recognition_input(image):
    """Return compact photometric evidence, including normalized dark tile boxes."""
    return _metrics(image)[0]


def _adjust_luma(luma, *, dark, low_contrast, ocr):
    """Apply a bounded shadow lift and local contrast mix, preserving highlights."""
    light = luma.astype(np.float32)
    corrected = light.copy()
    if dark:
        local = cv2.blur(luma, (max(3, luma.shape[1] // 16), max(3, luma.shape[0] // 16)))
        mask = np.clip((112. - local.astype(np.float32)) / 52., 0., 1.)
        toe = np.clip(light / 28., 0., 1.)
        shoulder = np.clip((154. - light) / 114., 0., 1.)
        corrected += (36. if ocr else 28.) * mask * toe * shoulder
    if low_contrast:
        grid = tuple(max(2, min(8, size // 20)) for size in (luma.shape[1], luma.shape[0]))
        bounded = np.clip(np.rint(corrected), 0, 255).astype(np.uint8)
        enhanced = cv2.createCLAHE(clipLimit=2., tileGridSize=grid).apply(bounded)
        delta = enhanced.astype(np.float32) - corrected
        corrected += (.45 if ocr else .30) * np.clip(delta, -30., 42.)
    limit = 50 if ocr else 38
    protected = (light < 10) | (light > 240)
    change = np.clip(corrected - light, -limit, limit)
    change[protected] = 0.
    return np.clip(np.rint(light + change), 0, 255).astype(np.uint8)


def prepare_recognition_input(image, *, purpose):
    """Prepare a recognition-only copy and return the applied decisions and measurements.

    `purpose` is `ocr` or `detector`. An adequate or uninformative input is returned
    by identity. Corrections preserve geometry, channel count, dtype and input bytes.
    """
    if purpose not in ("ocr", "detector"):
        raise ValueError("Recognition purpose must be ocr or detector.")
    before, detail_high, saturation_high = _metrics(image)
    evidence = {"applied": False, "reasons": [], "before": before}
    if min(image.shape[:2]) < 8 or before["detailContrast"] < 12 or detail_high < 27:
        return image, evidence
    is_ocr = purpose == "ocr"
    globally_dark = before["lumaP50"] < 90 and before["lumaP90"] < 159
    shadowed = before["shadowFraction"] >= .20 and len(before["shadowTiles"]) >= 2
    contrast_floor = 64 if is_ocr else 48
    low_contrast = (before["contrast"] < contrast_floor and before["detailContrast"] < contrast_floor + 12
                    and before["lumaP50"] <= 188)
    if not (globally_dark or shadowed or low_contrast):
        return image, evidence
    if globally_dark:
        evidence["reasons"].append("dark-input")
    elif shadowed:
        evidence["reasons"].append("local-shadows")
    if low_contrast:
        evidence["reasons"].append("low-contrast")
    channels = None if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    luma = image if channels is None else channels[:, :, 0]
    adjusted = _adjust_luma(luma, dark=globally_dark or shadowed, low_contrast=low_contrast, ocr=is_ocr)
    if np.array_equal(adjusted, luma):
        return image, {"applied": False, "reasons": [], "before": before}
    result = adjusted
    if channels is not None:
        protected = (luma < 10) | (luma > 240)
        muted = not is_ocr and .055 <= before["saturation"] < .16 and .14 <= saturation_high <= .38
        if not muted:
            # Preserve pixels outside the correction, including exact original channel values.
            protected |= adjusted == luma
        channels[:, :, 0] = adjusted
        if muted:
            # A small chroma lift can improve a genuinely muted color signal without inventing color.
            color = channels[:, :, 1:].astype(np.float32) - 128.
            channels[:, :, 1:] = np.clip(np.rint(color * 1.12 + 128.), 0, 255).astype(np.uint8)
            evidence["reasons"].append("muted-color")
        result = cv2.cvtColor(channels, cv2.COLOR_YCrCb2BGR)
        result[protected] = image[protected]
    evidence.update(applied=True, after=measure_recognition_input(result))
    return result, evidence
