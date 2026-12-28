"""Retry empty OCR crops with photometric corrections and optional enlargement."""

from pathlib import Path

from voice_paths import temporary_directory
from voice_studio.vision.frame_pool import read_frame
from voice_studio.vision.recognition_input_policy import MEASUREMENT_LIMITS, RETRY_LIMITS, current_recognition_inputs

MIN_RECOVERY_SCORE = .66


def small_text_view(image, facts):
    """Give a short, structured OCR crop more pixels without moving its source box."""
    import cv2
    import numpy as np

    height, width = image.shape[:2]
    if not 14 <= min(height, width) < 72 or max(height, width) > 700 or facts["before"]["detailContrast"] < 35:
        return image, facts
    from voice_studio.vision.recognition_photometry import measure_recognition_input

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    low, high = np.percentile(gray, (2, 98))
    stretched = np.rint((gray.astype(np.float32) - low) * (255 / max(high - low, 12))).clip(0, 255).astype(np.uint8)
    return stretched, {**facts, "applied": True,
                       "reasons": [*facts["reasons"], "small-text-view"], "after": measure_recognition_input(stretched)}


def prepared_ocr_job(job, folder, index, diagnostics):
    """Copy the corrected pixels, preserving the normalized OCR region transform."""
    import cv2
    from voice_studio.vision.recognition_photometry import prepare_recognition_input

    stamp, path, bounds, width, height = job
    if not Path(path).is_file():
        return None
    image = read_frame(path, cv2)
    if image is None or image.shape[:2] != (height, width):
        return None
    try:
        corrected, facts = prepare_recognition_input(image, purpose="ocr")
        corrected, facts = small_text_view(corrected, facts)
        target = folder / f"corrected-{index:04d}.png"
        written = facts["applied"] and cv2.imwrite(str(target), corrected)
    except (OSError, ValueError, cv2.error):
        return None
    if diagnostics is not None and not diagnostics.measured("ocr", facts, retry=written, time_ms=stamp):
        return None
    if not written:
        return None
    return stamp, target, bounds, corrected.shape[1], corrected.shape[0]


def retry_empty_ocr(jobs, batches, read, scope):
    """Read a bounded set of corrected crops and retain original reads verbatim."""
    eligible = [index for index, lines in enumerate(batches) if not lines][:MEASUREMENT_LIMITS["ocr"]]
    if not eligible:
        return batches
    diagnostics = current_recognition_inputs()
    limit = RETRY_LIMITS["ocr"] if diagnostics is None else diagnostics.remaining("ocr")
    if scope is not None:
        limit = scope.available(limit)
    if limit <= 0:
        return batches
    with temporary_directory(prefix="recognition-ocr-") as directory:
        selected = []
        for index in eligible:
            if diagnostics is not None and not diagnostics.remaining("ocr"):
                break
            if job := prepared_ocr_job(jobs[index], Path(directory), index, diagnostics):
                selected.append((index, job))
                if len(selected) >= limit:
                    break
        if scope is not None:
            selected = selected[:scope.reserve_adaptive(len(selected))]
        if not selected:
            return batches
        recovered, _ = read([job for _, job in selected])
    combined = list(batches)
    for (index, _), lines in zip(selected, recovered):
        accepted = [{**line, "adaptiveRead": True} for line in lines or ()
                    if line.get("score", 0) >= MIN_RECOVERY_SCORE]
        if accepted:
            combined[index] = accepted
            if diagnostics is not None:
                diagnostics.recovered("ocr", len(accepted))
    return combined
