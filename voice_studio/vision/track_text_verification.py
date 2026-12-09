"""Verify an OCR track using independent reads of its aligned native-frame crops."""

from collections import defaultdict
from hashlib import sha256
import os
from pathlib import Path
import re
import unicodedata

import cv2

from voice_studio.vision.scene_ocr import FULL, recognize
from voice_studio.vision.recognition_input_policy import suspend_adaptive_inputs
from voice_studio.vision.scene_sampling import evenly_spaced
from voice_studio.vision.track_clarity_plan import overlap

MIN_READ_SEPARATION_MS = 55
TEXTURE_RETRY_ENV = "VOICE_OCR_TEXTURE_RETRY"


def comparable_text(text):
    """Normalize case and spacing without treating look-alike letters as equal."""
    folded = unicodedata.normalize("NFKC", text).casefold()
    return tuple(re.findall(r"[^\W_]+", folded, flags=re.UNICODE))


def write_crop(folder, image, box, index):
    """Keep a small margin around the tracked line, returning its location in the crop."""
    h, w = image.shape[:2]
    x, y, width, height = box
    left, right = max(0, round((x - .13 * width) * w)), min(w, round((x + 1.13 * width) * w))
    top, bottom = max(0, round((y - .36 * height) * h)), min(h, round((y + 1.36 * height) * h))
    if right - left < 16 or bottom - top < 8:
        return None
    crop = image[top:bottom, left:right]
    scale = min(3, max(1, 54 / crop.shape[0]), 1024 / crop.shape[1])
    if scale != 1:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    path = Path(folder) / f"track-ocr-{index:03d}.png"
    if not cv2.imwrite(str(path), crop):
        return None
    target = [(x * w - left) / (right - left), (y * h - top) / (bottom - top),
              width * w / (right - left), height * h / (bottom - top)]
    return (index, path, FULL, crop.shape[1], crop.shape[0]), target


def verify_readings(label, observations):
    """Require two time-separated matching reads and reject unresolved contradictions."""
    expected = comparable_text(label)
    matching, conflicting = [], []
    for stamp, lines, target in sorted(observations, key=lambda row: row[0]):
        nearby = [(overlap(line["box"], target), comparable_text(line["text"])) for line in lines]
        nearby = [(coverage, text) for coverage, text in nearby if coverage >= .30 and text]
        if not nearby:
            continue
        _, reading = max(nearby, key=lambda item: item[0])
        destination = matching if reading == expected else conflicting
        if not destination or stamp - destination[-1] >= MIN_READ_SEPARATION_MS:
            destination.append(stamp)
    if len(matching) < 2 or len(matching) <= len(conflicting):
        return None
    return {"readingMs": matching[0], "confirmedAtMs": matching, "conflictingAtMs": conflicting}


def contrast_patch(image, width):
    """Magnify and normalize an unreadable crop using the existing retry settings."""
    scale = min(1.7, 1024 / width)
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)


def write_retry(job, image):
    """Keep retry geometry local to the written crop."""
    index, path, bounds, *_ = job
    destination = path.with_name(path.stem + "-contrast.png")
    if cv2.imwrite(str(destination), image):
        return index, destination, bounds, image.shape[1], image.shape[0]
    return None


def contrast_retry(job):
    """Prepare a single alternate read for an unreadable native crop."""
    image = cv2.imread(str(job[1]), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    return write_retry(job, contrast_patch(image, job[3]))


def tilted_retry(image, original, scratch):
    """Apply the experimental angle correction to the existing contrast retry."""
    from voice_studio.vision.ocr_texture_retry import align_retry, text_tilt

    tilt = text_tilt(original, scratch=scratch)
    return align_retry(image, tilt) if tilt is not None else (image, None)


def prepare_texture_retries(jobs, *, deskew=False):
    """Ignore exactly flat crops, reuse identical inputs and optionally straighten text."""
    scratch = None
    if deskew:
        from voice_studio.vision.frame_texture_grid import TextureGridScratch

        scratch = TextureGridScratch()
    retries, outputs, prior = [], {}, {}
    flat = reused = deskewed = 0
    for job in jobs:
        index, path, _, width, _ = job
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        minimum, maximum, *_ = cv2.minMaxLoc(image)
        if minimum == maximum:
            flat += 1
            continue
        identity = (image.shape, width, sha256(image).digest())
        if identity in prior:
            outputs[index] = prior[identity]
            reused += 1
            continue
        prepared = contrast_patch(image, width)
        prepared, inverse = tilted_retry(prepared, image, scratch) if deskew else (prepared, None)
        if retry := write_retry(job, prepared):
            retries.append(retry)
            outputs[index] = prior[identity] = (index, inverse)
            deskewed += inverse is not None
    return retries, outputs, {"flatSkipped": flat, "reused": reused, "deskewed": deskewed}


def verify_text_tracks(tracks, checks):
    """Publish early text only after a local OCR batch agrees on its spelling."""
    verdicts = defaultdict(list)
    with suspend_adaptive_inputs():
        readings, native_status = recognize([check[2] for check in checks], line_limit=5, keep_numbers=True, page_mode=7)
    unreadable = defaultdict(list)
    for index, _, job, _ in checks:
        if not readings.get(job[0]):
            unreadable[index].append(job)
    candidates = [job for jobs in unreadable.values() for job in evenly_spaced(jobs, 3)]
    mode = os.getenv(TEXTURE_RETRY_ENV, "reuse")
    reuse_enabled = mode != "0"
    if reuse_enabled:
        retries, outputs, texture_stats = prepare_texture_retries(candidates, deskew=mode == "1")
    else:
        retries = [prepared for job in candidates if (prepared := contrast_retry(job))]
    # Each source frame contributes at most one vote, even after a contrast retry.
    recovered, retry_status = recognize(retries, line_limit=5, keep_numbers=True, page_mode=11, backend="tesseract")
    if reuse_enabled:
        for index, (original, inverse) in outputs.items():
            if not (lines := recovered.get(original)):
                continue
            if inverse is not None:
                from voice_studio.vision.ocr_texture_retry import restore_retry_lines

                lines = restore_retry_lines(lines, inverse)
            if lines:
                readings[index] = lines
    else:
        readings.update(recovered)
    for index, stamp, job, target in checks:
        verdicts[index].append((stamp, readings.get(job[0], []), target))
    verified, checked = [], 0
    for index, track in enumerate(tracks):
        if track["kind"] != "text":
            verified.append(track)
            continue
        checked += 1
        proof = verify_readings(track["label"], verdicts[index])
        if proof and all(stamp >= track["firstObservedMs"] for stamp in proof["conflictingAtMs"]):
            verified.append({**track, "readingMs": proof["readingMs"], "ocrVerification": proof})
    available = not checks or any(status == "ok" for status in [*native_status.values(), *retry_status.values()])
    statistics = {"candidates": checked, "confirmed": sum(row["kind"] == "text" for row in verified),
                  "nativeCrops": len(checks), "contrastRetries": len(retries)}
    if reuse_enabled:
        statistics["textureRetry"] = texture_stats
    if not readings and not available:
        statistics["status"] = "unavailable"
    return verified, statistics
