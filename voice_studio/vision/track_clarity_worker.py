"""Extend a visual observation backwards only while its local image evidence holds."""

import json
import logging
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

from voice_studio.vision.track_clarity_plan import normalized_box, overlap

MAX_STEP_MS = 95
ANCHOR_CLOCK_TOLERANCE_MS = 48
LK_OPTIONS = {"winSize": (21, 21), "maxLevel": 3}


def pixel_box(box, shape):
    """Convert a normalized source rectangle to the aligned grayscale raster."""
    height, width = shape
    x, y, w, h = box
    return np.array([x * width, y * height, w * width, h * height], dtype=np.float32)


def patch_signature(gray, bounds):
    """Sample texture inside the box, allowing a brief drop in focus."""
    x, y, w, h = bounds
    if min(w, h) < 8:
        return None
    patch = cv2.getRectSubPix(gray, (max(1, round(w * .86)), max(1, round(h * .86))),
                             (float(x + w / 2), float(y + h / 2)))
    patch = cv2.resize(patch, (42, 28), interpolation=cv2.INTER_AREA)
    smoothed = cv2.GaussianBlur(patch, (5, 5), 0).astype(np.float32)
    smoothed -= smoothed.mean()
    magnitude = float(np.linalg.norm(smoothed))
    return smoothed / magnitude if magnitude >= 70 else None


def roi_points(gray, bounds):
    """Use only feature points inside the measured entity, with a small edge margin."""
    x, y, w, h = bounds
    height, width = gray.shape
    left, top = max(0, int(x + .05 * w)), max(0, int(y + .05 * h))
    right, bottom = min(width, int(x + .95 * w)), min(height, int(y + .95 * h))
    if right - left < 7 or bottom - top < 7:
        return None
    points = cv2.goodFeaturesToTrack(gray[top:bottom, left:right], maxCorners=55, qualityLevel=.012,
                                    minDistance=3, blockSize=3)
    return None if points is None else points + np.float32([left, top])


def reciprocal_points(current, earlier, points):
    """Discard LK tracks that cannot return to their original pixel."""
    previous, status, error = cv2.calcOpticalFlowPyrLK(current, earlier, points, None, **LK_OPTIONS)
    if previous is None or status is None or error is None:
        return None
    valid = (status.ravel() != 0) & (error.ravel() <= 27) & np.isfinite(previous[:, 0]).all(axis=1)
    original, previous = points[valid], previous[valid]
    if len(original) < 5:
        return None
    returned, status, _ = cv2.calcOpticalFlowPyrLK(earlier, current, previous, None, **LK_OPTIONS)
    if returned is None or status is None:
        return None
    keep = (status.ravel() != 0) & (np.linalg.norm(returned[:, 0] - original[:, 0], axis=1) <= 1.4)
    return original[keep, 0], previous[keep, 0]


def refine_box(current, earlier, box, reference, kind):
    """Fit a local transform and verify it against the original clear crop."""
    h, w = current.shape
    bounds = pixel_box(box, current.shape)
    points = roi_points(current, bounds)
    if points is None or len(points) < 6:
        return None
    # Light smoothing keeps the flow error comparable when focus changes between frames.
    current_flow = cv2.GaussianBlur(current, (3, 3), 0)
    earlier_flow = cv2.GaussianBlur(earlier, (3, 3), 0)
    matched = reciprocal_points(current_flow, earlier_flow, points)
    if matched is None:
        return None
    original, previous = matched
    if len(original) < max(5, .40 * len(points)):
        return None
    affine, mask = cv2.estimateAffinePartial2D(original, previous, method=cv2.RANSAC,
                                              ransacReprojThreshold=1.8, maxIters=120)
    if affine is None or mask is None or not np.isfinite(affine).all():
        return None
    keep = mask.ravel().astype(bool)
    support = int(keep.sum())
    if support < max(5, .72 * len(original)):
        return None
    extent = np.ptp(original[keep], axis=0) / bounds[2:]
    if extent[0] < .24 or extent[1] < .18:
        return None
    scale = float(np.hypot(affine[0, 0], affine[1, 0]))
    if not .81 <= scale <= 1.22 or abs(affine[1, 0]) > .19:
        return None
    center = bounds[:2] + bounds[2:] / 2
    projected = affine[:, :2] @ center + affine[:, 2]
    size = bounds[2:] * scale
    if np.max(np.abs((projected - center) / [w, h])) > .065:
        return None
    pixel = np.r_[projected - size / 2, size]
    result = normalized_box((pixel / [w, h, w, h]).tolist())
    if result is None:
        return None
    sample = patch_signature(earlier, pixel)
    if sample is None:
        return None
    similarity = float((sample * reference).sum())
    if similarity < (.78 if kind == "text" else .65):
        return None
    return result, support, round(similarity, 3)


def same_scene(current, earlier):
    """Veto abrupt appearance changes even if the upstream cut list is incomplete."""
    first = cv2.resize(current, (48, 28), interpolation=cv2.INTER_AREA)
    second = cv2.resize(earlier, (48, 28), interpolation=cv2.INTER_AREA)
    delta = cv2.absdiff(first, second)
    return float(delta.mean()) < 38 and float((delta >= 55).mean()) < .36


def backtrack(frames, anchor):
    """Check contiguous native images from the clear anchor back to the first published interval."""
    if not frames:
        return None
    position = min(range(len(frames)), key=lambda i: abs(frames[i][0] - anchor["anchorMs"]))
    stamp, image = frames[position]
    if abs(stamp - anchor["anchorMs"]) > ANCHOR_CLOCK_TOLERANCE_MS:
        return None
    box = anchor["box"]
    reference = patch_signature(image, pixel_box(box, image.shape))
    if reference is None:
        return None
    recovered = []
    for earlier_ms, earlier in reversed(frames[:position]):
        if (earlier_ms < anchor["earliestMs"] or not 0 < stamp - earlier_ms <= MAX_STEP_MS
                or earlier.shape != image.shape or not same_scene(image, earlier)):
            break
        fit = refine_box(image, earlier, box, reference, anchor["kind"])
        if fit is None:
            break
        box, support, resemblance = fit
        if any(abs(earlier_ms - at) <= 32 and overlap(box, other) >= .25 for at, other in anchor["competitors"]):
            break
        if earlier_ms < anchor["firstObservedMs"]:
            recovered.append({"timeMs": earlier_ms, "endMs": min(stamp, anchor["firstObservedMs"]),
                              "box": [round(value, 5) for value in box], "support": support,
                              "appearance": resemblance})
        stamp, image = earlier_ms, earlier
    if len(recovered) < 2 or anchor["firstObservedMs"] - recovered[-1]["timeMs"] < 65:
        return None
    result = {key: anchor[key] for key in ("kind", "track", "label", "anchorMs", "firstObservedMs", "shotStartMs")}
    if anchor["kind"] == "text":
        result["readingMs"] = anchor["anchorMs"]
    result.update(visibleFromMs=recovered[-1]["timeMs"], samples=list(reversed(recovered)))
    return result


def text_crop_samples(frames, anchor, track):
    """Sample earlier verified boxes, then follow the same line to at most three later reads."""
    from voice_studio.vision.track_text_verification import MIN_READ_SEPARATION_MS

    position = min(range(len(frames)), key=lambda index: abs(frames[index][0] - anchor["anchorMs"]))
    stamp, image = frames[position]
    box = anchor["box"]
    reference = patch_signature(image, pixel_box(box, image.shape))
    recovered = {sample["timeMs"]: sample["box"] for sample in track["samples"]}
    prior = [(at, picture, recovered[at]) for at, picture in frames[:position] if at in recovered
             and MIN_READ_SEPARATION_MS <= stamp - at <= 240]
    selected = []
    if prior:
        selected.append(prior[0])
        if prior[-1][0] - prior[0][0] >= MIN_READ_SEPARATION_MS:
            selected.append(prior[-1])
    selected.append((stamp, image, box))
    for later_ms, later in frames[position + 1:]:
        if (not 0 < later_ms - stamp <= MAX_STEP_MS or later.shape != image.shape
                or not same_scene(image, later)):
            break
        fitted = refine_box(image, later, box, reference, "text")
        if fitted is None:
            break
        box = fitted[0]
        if later_ms - selected[-1][0] >= MIN_READ_SEPARATION_MS:
            selected.append((later_ms, later, box))
            if len(selected) >= 5:
                break
        stamp, image = later_ms, later
    return selected


def run(folder):
    """Read a bounded batch of local decoded windows, releasing each after use."""
    from voice_studio.vision.track_text_verification import verify_text_tracks, write_crop

    cv2.setNumThreads(2)
    request = json.loads((folder / "tracking.json").read_text(encoding="utf-8"))
    tracks = []
    checks = []
    for window in request:
        frames = [(stamp, image) for stamp, filename in window["frames"]
                  if (image := cv2.imread(str(folder / filename), cv2.IMREAD_GRAYSCALE)) is not None]
        for anchor in window["anchors"]:
            if result := backtrack(frames, anchor):
                if result["kind"] == "text":
                    for stamp, image, box in text_crop_samples(frames, anchor, result):
                        if crop := write_crop(folder, image, box, len(checks)):
                            checks.append((len(tracks), stamp, *crop))
                tracks.append(result)
    try:
        tracks, verification = verify_text_tracks(tracks, checks)
    except (OSError, ValueError, subprocess.SubprocessError, cv2.error):
        logging.getLogger(__name__).exception("Track OCR verification unavailable")
        verification = {"status": "unavailable", "nativeCrops": len(checks)}
        tracks = [track for track in tracks if track["kind"] != "text"]
    return {"tracks": tracks, "textVerification": verification}


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), ensure_ascii=False, allow_nan=False))
