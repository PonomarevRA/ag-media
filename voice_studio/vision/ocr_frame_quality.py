"""Bounded local stroke measurements for ranking already verified OCR crops."""

import cv2
import numpy as np

QUALITY_SIDE = 256


def laplacian_sharpness(gray):
    """Measure the existing backtracking sharpness baseline at its original scale."""
    scaled = cv2.resize(gray, (48, 48), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(cv2.GaussianBlur(scaled, (3, 3), 0), cv2.CV_32F).var())


def glyph_components(gray):
    """Describe aligned stroke components at both contrast polarities, without reading them."""
    height, width = gray.shape
    window = min(31, max(9, (height // 3) | 1))
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, window, 9)
    readings = []
    labels = None
    for invert in (False, True):
        # Only component statistics survive the pass, so both polarities can share the rasters.
        if invert:
            cv2.bitwise_not(ink, dst=ink)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(ink, labels=labels, connectivity=8)
        x, y, w, h, area = stats[1:].T
        valid = ((h >= max(3, .08 * height)) & (h <= .92 * height) &
                 (w >= 2) & (w <= 1.8 * h) & (area >= .13 * w * h) &
                 (x > 0) & (y > 0) & (x + w < width) & (y + h < height))
        # Require several similarly sized, aligned components before crediting glyph size.
        h = h[valid]
        if len(h) < 3:
            continue
        character = float(np.median(h))
        centers = np.rint(y[valid] + h * .5).astype(np.int32)
        similar = abs(h - character) <= .52 * character
        center_counts = np.bincount(centers[similar], minlength=height)
        cumulative = np.pad(center_counts.cumsum(), (1, 0))
        radius = max(1, int(.40 * character))
        nearby = cumulative[np.minimum(height, centers + radius + 1)] - cumulative[np.maximum(0, centers - radius)]
        aligned = (nearby >= 3) & similar
        support = min(1., int(aligned.sum()) / 8)
        if support > 0:
            readings.append((support, character))
    return max(readings, default=(0., 0.))


def measure_ocr_frame(image, source_height_px=None):
    """Rank a crop without changing it or consuming an OCR call.

    Glyph height is a component-based estimate in the input frame's pixel scale.
    Percentile stroke contrast and edge strength reward legibility on a common scale.
    """
    if min(image.shape[:2]) < 8:
        return {"score": 0., "sharpness": 0., "contrast": 0., "glyphHeightPx": None,
                "strokeSupport": 0., "brightFlat": 0.}
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    height, width = gray.shape
    scale = min(1., QUALITY_SIDE / max(height, width))
    if scale < 1:
        gray = cv2.resize(gray, (max(8, round(width * scale)), max(8, round(height * scale))),
                          interpolation=cv2.INTER_AREA)

    base = cv2.GaussianBlur(gray, (3, 3), .6)
    coarse = cv2.GaussianBlur(gray, (0, 0), 2.1)
    detail = cv2.absdiff(base, coarse)
    contrast = min(1., float(np.percentile(detail, 93, overwrite_input=True)) / 40.)
    gx = cv2.Sobel(base, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(base, cv2.CV_32F, 0, 1, ksize=3)
    edges = cv2.magnitude(gx, gy, gx)
    # The blur and contrast rasters can become masks once their measurements are complete.
    cv2.compare(gray, 243, cv2.CMP_GE, dst=coarse)
    cv2.compare(edges, 14, cv2.CMP_LE, dst=detail)
    cv2.bitwise_and(coarse, detail, dst=detail)
    bright_flat = cv2.countNonZero(detail) / detail.size
    sharpness = min(1., float(np.percentile(edges, 93, overwrite_input=True)) / 350.)
    stroke_support, estimated_height = glyph_components(base)
    source_height = height if source_height_px is None else float(source_height_px)
    glyph_height = estimated_height * source_height / gray.shape[0] if estimated_height else None
    scale_score = min(1., (glyph_height or 0.) / 18.) * stroke_support
    # A white page can be sharp and readable. Flat highlights only discount weak lines.
    penalty = .09 * bright_flat * (1. - stroke_support)
    score = max(0., .31 * sharpness + .24 * contrast + .25 * stroke_support + .20 * scale_score - penalty)
    return {"score": round(score, 4), "sharpness": round(sharpness, 4), "contrast": round(contrast, 4),
            "glyphHeightPx": round(glyph_height, 1) if glyph_height is not None else None,
            "strokeSupport": round(stroke_support, 4), "brightFlat": round(bright_flat, 4)}


def measure_text_box(image, box):
    """Measure a tracked text rectangle without the OCR crop's extra background margin."""
    height, width = image.shape[:2]
    x, y, span_x, span_y = box
    left, top = max(0, round(x * width)), max(0, round(y * height))
    right, bottom = min(width, round((x + span_x) * width)), min(height, round((y + span_y) * height))
    return measure_ocr_frame(image[top:bottom, left:right])
