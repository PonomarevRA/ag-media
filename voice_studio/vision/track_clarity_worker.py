"""Extend a visual observation backwards only while its local image evidence holds."""

from itertools import combinations
import json
import logging
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

from voice_studio.vision.ocr_frame_quality import laplacian_sharpness, measure_text_box
from voice_studio.vision.recognition_input_policy import ocr_selection_mode
from voice_studio.vision.track_clarity_plan import normalized_box, overlap

MAX_STEP_MS = 95
ANCHOR_CLOCK_TOLERANCE_MS = 48
MEASURED_BOX_OVERLAP = .42
MAX_TEXT_CANDIDATES_PER_SIDE = 10
MAX_TEXT_FORWARD_MS = 640
LK_OPTIONS = {"winSize": (21, 21), "maxLevel": 3}


def pixel_box(box, shape):
    """Convert a normalized source rectangle to the aligned grayscale raster."""
    height, width = shape
    x, y, w, h = box
    return np.array([x * width, y * height, w * width, h * height], dtype=np.float32)


def inner_patch(gray, bounds):
    """Crop the inside of a measured box to limit contamination by the background."""
    x, y, w, h = bounds
    if min(w, h) < 8:
        return None
    return cv2.getRectSubPix(gray, (max(1, round(w * .86)), max(1, round(h * .86))),
                            (float(x + w / 2), float(y + h / 2)))


def patch_signature(gray, bounds):
    """Sample texture inside the box, allowing a brief drop in focus."""
    patch = inner_patch(gray, bounds)
    if patch is None:
        return None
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


def point_affine(current, earlier, bounds, points):
    """Fit a rigid transform with sufficient reciprocal points across the original box."""
    if points is None or len(points) < 6:
        return None
    matched = reciprocal_points(current, earlier, points)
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
    return affine, scale, support


def refine_box(current, earlier, box, reference, kind):
    """Fit a local transform and verify it against the original clear crop."""
    h, w = current.shape
    bounds = pixel_box(box, current.shape)
    # Light smoothing keeps the flow error comparable when focus changes between frames.
    current_flow = cv2.GaussianBlur(current, (3, 3), 0)
    earlier_flow = cv2.GaussianBlur(earlier, (3, 3), 0)
    transform = point_affine(current_flow, earlier_flow, bounds, roi_points(current, bounds))
    if transform is None and kind == "head":
        # The mouth and jaw move independently during speech. Use the upper face
        # for the rigid fit, keeping the same checks against the whole crop below.
        x, y, width, height = bounds
        upper = np.array([x + .10 * width, y + .06 * height, .80 * width, .54 * height])
        transform = point_affine(current_flow, earlier_flow, bounds, roi_points(current, upper))
    if transform is None:
        return None
    affine, scale, support = transform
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


def has_competitor(anchor, stamp, box):
    """Reject any candidate that could belong to a nearby measured track."""
    return any(abs(stamp - at) <= 32 and overlap(box, other) >= .25 for at, other in anchor["competitors"])


def nearest_native_frame(frames, stamp):
    """Resolve a detector timestamp to one native presentation frame within tolerance."""
    position = min(range(len(frames)), key=lambda index: abs(frames[index][0] - stamp))
    return position if abs(frames[position][0] - stamp) <= ANCHOR_CLOCK_TOLERANCE_MS else None


def choose_measured_anchor(frames, anchor):
    """Pick the sharpest usable native frame that can be checked against an earlier measurement."""
    measured = {}
    for at, box in anchor["measuredBoxes"]:
        position = nearest_native_frame(frames, at)
        if position is not None:
            measured.setdefault(position, (at, box))
    if len(measured) < 2:
        return None
    first = min(measured)
    if measured[first][0] != anchor["firstObservedMs"]:
        return None
    selected = None
    best_score = -1.
    for position, (at, box) in measured.items():
        stamp, image = frames[position]
        if position == first or has_competitor(anchor, stamp, box):
            continue
        bounds = pixel_box(box, image.shape)
        patch = inner_patch(image, bounds)
        if patch is None:
            continue
        # Suppress fine compression noise before ranking sharpness at a common crop scale.
        sharpness = laplacian_sharpness(patch)
        if sharpness > best_score and (signature := patch_signature(image, bounds)) is not None:
            best_score = sharpness
            selected = position, at, box, signature, first, measured
    return selected


def backtrack(frames, anchor):
    """Check contiguous native images from the clear anchor back to the first published interval."""
    if not frames:
        return None
    measured = {}
    if "measuredBoxes" in anchor:
        selected = choose_measured_anchor(frames, anchor)
        if selected is None:
            return None
        position, reference_ms, box, reference, first_position, measured = selected
    else:
        reference_ms, box = anchor["anchorMs"], anchor["box"]
        position = nearest_native_frame(frames, reference_ms)
        if position is None:
            return None
        image = frames[position][1]
        reference = patch_signature(image, pixel_box(box, image.shape))
        if reference is None:
            return None
        first_position = position
    stamp, image = frames[position]
    anchor_frame = stamp
    measured_support = [reference_ms]
    recovered = []
    for index in range(position - 1, -1, -1):
        earlier_ms, earlier = frames[index]
        if (earlier_ms < anchor["earliestMs"] or not 0 < stamp - earlier_ms <= MAX_STEP_MS
                or earlier.shape != image.shape or not same_scene(image, earlier)):
            break
        fit = refine_box(image, earlier, box, reference, anchor["kind"])
        if fit is None:
            break
        box, support, resemblance = fit
        if has_competitor(anchor, earlier_ms, box):
            break
        if index in measured:
            at, measured_box = measured[index]
            if overlap(box, measured_box) < MEASURED_BOX_OVERLAP:
                break
            measured_support.append(at)
        if index < first_position and earlier_ms < anchor["firstObservedMs"]:
            recovered.append({"timeMs": earlier_ms, "endMs": min(stamp, anchor["firstObservedMs"]),
                              "box": [round(value, 5) for value in box], "support": support,
                              "appearance": resemblance})
        stamp, image = earlier_ms, earlier
    if len(recovered) < 2 or anchor["firstObservedMs"] - recovered[-1]["timeMs"] < 65:
        return None
    result = {key: anchor[key] for key in ("kind", "track", "label", "anchorMs", "firstObservedMs", "shotStartMs")}
    if measured:
        if len(measured_support) < 2 or anchor["firstObservedMs"] not in measured_support:
            return None
        result.update(anchorMs=reference_ms, anchorObservedMs=reference_ms, anchorFrameMs=anchor_frame,
                      measuredSupportMs=sorted(measured_support), basis="optical-flow-verified")
    elif anchor["kind"] == "person":
        result["basis"] = "optical-flow-legacy-anchor"
    if anchor["kind"] == "text":
        result["readingMs"] = anchor["anchorMs"]
    result.update(visibleFromMs=recovered[-1]["timeMs"], samples=list(reversed(recovered)))
    return result


def text_crop_candidates(frames, anchor, track):
    """Return the original OCR crops and alternate verified boxes on the same text track."""
    from voice_studio.vision.scene_sampling import evenly_spaced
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
    pivot = stamp
    stop = min(anchor.get("stopMs", pivot + MAX_TEXT_FORWARD_MS + 1), pivot + MAX_TEXT_FORWARD_MS + 1)
    later_candidates = []
    for later_ms, later in frames[position + 1:]:
        if (later_ms >= stop or not 0 < later_ms - stamp <= MAX_STEP_MS
                or later.shape != image.shape or not same_scene(image, later)):
            break
        fitted = refine_box(image, later, box, reference, "text")
        if fitted is None:
            break
        box = fitted[0]
        if later_ms - pivot >= MIN_READ_SEPARATION_MS:
            later_candidates.append((later_ms, later, box))
            if len(selected) < 5 and later_ms - selected[-1][0] >= MIN_READ_SEPARATION_MS:
                selected.append((later_ms, later, box))
        stamp, image = later_ms, later
    alternate = (evenly_spaced(prior, MAX_TEXT_CANDIDATES_PER_SIDE)
                 + evenly_spaced(later_candidates, MAX_TEXT_CANDIDATES_PER_SIDE))
    return selected, alternate, pivot


def rank_text_side(incumbent, candidates, quality):
    """Choose more legible crops while keeping each vote time-separated and the count fixed."""
    from voice_studio.vision.track_text_verification import MIN_READ_SEPARATION_MS

    if not incumbent:
        return []
    best = incumbent
    original_score = best_score = sum(quality[row[0]]["score"] for row in incumbent)
    for group in combinations(candidates, len(incumbent)):
        if any(right[0] - left[0] < MIN_READ_SEPARATION_MS for left, right in zip(group, group[1:])):
            continue
        score = sum(quality[row[0]]["score"] for row in group)
        if score > best_score:
            best, best_score = group, score
    return list(best) if best_score > original_score + .02 else incumbent


def select_text_crops(baseline, alternatives, pivot, selection_mode):
    """Preserve the original anchor and rank the remaining same-track OCR votes."""
    by_stamp = {row[0]: row for row in (*baseline, *alternatives)}
    quality = {stamp: measure_text_box(row[1], row[2]) for stamp, row in by_stamp.items()}
    selected = baseline
    if selection_mode != "legacy":
        candidates = sorted(by_stamp.values(), key=lambda row: row[0])
        early = rank_text_side([row for row in baseline if row[0] < pivot],
                               [row for row in candidates if row[0] < pivot], quality)
        late = rank_text_side([row for row in baseline if row[0] > pivot],
                              [row for row in candidates if row[0] > pivot], quality)
        selected = [*early, by_stamp[pivot], *late]
    best = max(selected, key=lambda row: (quality[row[0]]["score"], -row[0]))[0]
    return selected, {"timeMs": best, "quality": quality[best], "candidateCount": len(quality)}



def run(folder):
    """Read a bounded batch of local decoded windows, releasing each after use."""
    from voice_studio.vision.track_text_verification import verify_text_tracks, write_crop

    cv2.setNumThreads(2)
    request = json.loads((folder / "tracking.json").read_text(encoding="utf-8"))
    tracks = []
    checks = []
    selections = []
    selection_mode = ocr_selection_mode()
    for window in request:
        frames = [(stamp, image) for stamp, filename in window["frames"]
                  if (image := cv2.imread(str(folder / filename), cv2.IMREAD_GRAYSCALE)) is not None]
        for anchor in window["anchors"]:
            if result := backtrack(frames, anchor):
                if result["kind"] == "text":
                    baseline, alternatives, pivot = text_crop_candidates(frames, anchor, result)
                    chosen, selection = select_text_crops(baseline, alternatives, pivot, selection_mode)
                    queued = []
                    for stamp, image, box in chosen:
                        if crop := write_crop(folder, image, box, len(checks)):
                            checks.append((len(tracks), stamp, *crop))
                            queued.append(stamp)
                    result["_ocrSelectionIndex"] = len(selections)
                    selections.append({**selection, "track": result["track"], "label": result["label"],
                                       "firstObservedMs": result["firstObservedMs"], "selectedTimeMs": queued,
                                       "verified": False})
                tracks.append(result)
    try:
        tracks, verification = verify_text_tracks(tracks, checks)
    except (OSError, ValueError, subprocess.SubprocessError, cv2.error):
        logging.getLogger(__name__).exception("Track OCR verification unavailable")
        verification = {"status": "unavailable", "nativeCrops": len(checks)}
        tracks = [track for track in tracks if track["kind"] != "text"]
    for track in tracks:
        ordinal = track.pop("_ocrSelectionIndex", None)
        if ordinal is not None:
            selections[ordinal].update(verified=True, readingMs=track["readingMs"])
    return {"tracks": tracks, "textVerification": verification,
            "ocrFrameSelection": {"selectionMode": selection_mode, "samples": selections}}


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), ensure_ascii=False, allow_nan=False))
