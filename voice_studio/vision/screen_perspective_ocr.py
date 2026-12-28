"""Add bounded, projectively verified display readings to the ordinary scene OCR."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from time import perf_counter

import cv2
import numpy as np

from voice_studio.vision.frame_pool import read_frame
from voice_studio.vision.ocr_frame_quality import measure_ocr_frame
from voice_studio.vision.recognition_input_policy import ocr_selection_mode, suspend_adaptive_inputs
from voice_studio.vision.scene_ocr import FULL, recognize
from voice_studio.vision.scene_objects import iou
from voice_studio.vision.screen_perspective import DISPLAY_LABELS, find_display_quad, rectify_display

MAX_CHECKS = 12
MAX_CHECKS_PER_SHOT = 4
MAX_DISPLAYS_PER_SHOT = 2
MIN_SAMPLE_GAP_MS = 220


def picture_box(box, inverse, size, crop):
    """Project a reading's four corners back to the frame and clamp the enclosing box."""
    x, y, width, height = box
    left, top, span_x, span_y = crop
    points = np.array([[[left + x * span_x, top + y * span_y],
                        [left + (x + width) * span_x, top + y * span_y],
                        [left + (x + width) * span_x, top + (y + height) * span_y],
                        [left + x * span_x, top + (y + height) * span_y]]], dtype=np.float32)
    projected = np.clip(cv2.perspectiveTransform(points, inverse)[0] / size, 0., 1.)
    start, end = projected.min(axis=0), projected.max(axis=0)
    return np.round([*start, *(end - start)], 4).tolist()


def write_display_job(folder, jobs, image, projection, stamp, prefix):
    """Queue the OCR image with its exact transform and dimensions."""
    path = folder / f"perspective-{prefix}-{len(jobs)}.png"
    height, width = image.shape[:2]
    if cv2.imwrite(str(path), image, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
        jobs.append(((stamp, path, FULL, width, height), projection))


@dataclass
class DisplayFrame:
    """Keep a qualified source observation and its exact rectified view together."""

    stamp: int
    shot: int
    label: str
    image: np.ndarray
    inverse: np.ndarray
    size: tuple
    corners: list
    quality: dict


def display_band(width, height):
    """Find the title band used by the existing laptop OCR pass."""
    x = round(width / 90)
    return x, round(height * .70), width - x, round(height * .92)


def measure_display(stamp, shot, path, item):
    """Verify the quadrilateral, then measure quality in rectified coordinates."""
    image = read_frame(path, cv2)
    if image is None:
        return None
    label = item["label"]
    quad = find_display_quad(image, item["box"], label)
    if quad is None:
        return None
    rectified, inverse = rectify_display(image, quad)
    height, width = rectified.shape[:2]
    source_height = .5 * (np.linalg.norm(quad[3] - quad[0]) + np.linalg.norm(quad[2] - quad[1]))
    crop = rectified
    if label == "laptop":
        left, top, right, bottom = display_band(width, height)
        crop = rectified[top:bottom, left:right]
        source_height *= (bottom - top) / height
    size = (image.shape[1], image.shape[0])
    return DisplayFrame(stamp, shot, label, rectified, inverse, size, np.round(quad / size, 5).tolist(),
                        measure_ocr_frame(crop, source_height))


def display_pool(candidates):
    """Reproduce detector-order selection first, then inspect bounded alternate frames."""
    shots = defaultdict(list)
    for stamp, shot, path, item in candidates:
        shots[shot].append((stamp, shot, path, item))
    for items in shots.values():
        items.sort(key=lambda row: -row[3]["score"])

    incumbent = defaultdict(list)
    considered, deferred = [], []
    attempts = 0
    # A round checks at most one candidate per shot so long shots cannot monopolize the pool.
    for index in range(MAX_CHECKS_PER_SHOT):
        for shot, items in shots.items():
            if index >= len(items):
                continue
            if attempts >= MAX_CHECKS:
                return incumbent, considered, attempts
            candidate = items[index]
            if (len(incumbent[shot]) >= MAX_DISPLAYS_PER_SHOT or
                    any(abs(candidate[0] - frame.stamp) < MIN_SAMPLE_GAP_MS for frame in incumbent[shot])):
                deferred.append(candidate)
                continue
            attempts += 1
            if frame := measure_display(*candidate):
                incumbent[shot].append(frame)
                considered.append(frame)
    for candidate in deferred[:MAX_CHECKS - attempts]:
        attempts += 1
        if frame := measure_display(*candidate):
            considered.append(frame)
    return incumbent, considered, attempts


def same_display(earlier, later):
    """Avoid swapping to a different display in the same shot."""
    if earlier.label != later.label:
        return False

    def enclosing_box(frame):
        """Convert corners to the source box used for the overlap check."""
        x, y = zip(*frame.corners)
        return min(x), min(y), max(x) - min(x), max(y) - min(y)

    return iou(enclosing_box(earlier), enclosing_box(later)) >= .35


def rank_displays(incumbent, considered, mode):
    """Select clearer displays without changing the number or layout of OCR passes."""
    if mode == "legacy":
        legacy = {id(frame) for rows in incumbent.values() for frame in rows}
        return [frame for frame in considered if id(frame) in legacy]
    alternatives = defaultdict(list)
    for frame in considered:
        alternatives[frame.shot].append(frame)
    selected = []
    for shot, old in incumbent.items():
        if not old:
            continue
        original_score = sum(frame.quality["score"] for frame in old)
        best, best_score = old, original_score
        for group in combinations(alternatives[shot], len(old)):
            if len(group) == 2 and abs(group[0].stamp - group[1].stamp) < MIN_SAMPLE_GAP_MS:
                continue
            if not (all(same_display(a, b) for a, b in zip(old, group))
                    or all(same_display(a, b) for a, b in zip(old, reversed(group)))):
                continue
            score = sum(frame.quality["score"] for frame in group)
            if score > best_score:
                best, best_score = group, score
        selected.extend(best if best_score > original_score + .02 else old)
    chosen = {id(frame) for frame in selected}
    return [frame for frame in considered if id(frame) in chosen]


def display_jobs(folder, selected):
    """Prepare the unmodified full and focused OCR inputs for the chosen displays."""
    primary, detail = [], []
    clahe = None
    for frame in selected:
        height, width = frame.image.shape[:2]
        write_display_job(folder, primary, frame.image, (frame.inverse, frame.size, (0, 0, width, height)),
                          frame.stamp, "full")
        if frame.label == "laptop":
            x, y, right, bottom = display_band(width, height)
            band = cv2.cvtColor(frame.image[y:bottom, x:right], cv2.COLOR_BGR2GRAY)
            if clahe is None:
                clahe = cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 4))
            write_display_job(folder, detail, clahe.apply(band),
                              (frame.inverse, frame.size, (x, y, right - x, bottom - y)), frame.stamp, "line")
    return primary, detail


def display_sample(frame, selected):
    """Expose source time and geometry separately from the pre-OCR quality estimate."""
    return {"timeMs": frame.stamp, "shot": frame.shot, "label": frame.label, "corners": frame.corners,
            "selected": selected, "quality": frame.quality}


def add_display_readings(jobs, readings, *, page_mode):
    """Merge screen text as extra evidence while preserving ordinary OCR at the same spot."""
    if not jobs:
        return 0, {}
    # A unique job index lets reads at the same source time keep their own inverse homography.
    indexed = [(index, *job[1:]) for index, (job, _) in enumerate(jobs)]
    restored, statuses = recognize(indexed, page_mode=page_mode, line_limit=12, compile_vision=False)
    added = 0
    for index, lines in restored.items():
        (stamp, *_), (inverse, size, crop) = jobs[index]
        frame = readings.setdefault(stamp, [])
        for line in lines:
            box = picture_box(line["box"], inverse, size, crop)
            if min(box[2:]) <= 0 or any(iou(box, prior["box"]) >= .35 for prior in frame):
                continue
            frame.append({**line, "box": box, "recognitionInput": "screen-perspective"})
            added += 1
        frame.sort(key=lambda row: (row["box"][1], row["box"][0]))
    return added, statuses


def retry_display_ocr(folder, candidates, readings, *, selection_mode=None):
    """Try a sparse read of verified displays and a single laptop title band per display."""
    started = perf_counter()
    selection_mode = ocr_selection_mode(selection_mode)
    baseline, considered, attempts = display_pool(candidates)
    selected = rank_displays(baseline, considered, selection_mode)
    primary, detail = display_jobs(folder, selected)
    chosen = {id(frame) for frame in selected}
    with suspend_adaptive_inputs():
        # A focused read gets first choice only among the new perspective results.
        focused, focus_status = add_display_readings(detail, readings, page_mode=7)
        wide, wide_status = add_display_readings(primary, readings, page_mode=11)
    statuses = {**wide_status, **{f"line-{name}": status for name, status in focus_status.items()}}
    return {"checks": attempts, "displays": len(primary), "ocrCrops": len(primary) + len(detail),
            "addedLines": wide + focused, "ocrStatuses": statuses, "selectionMode": selection_mode,
            "samples": [display_sample(frame, True) for frame in selected],
            "considered": [display_sample(frame, id(frame) in chosen) for frame in considered],
            "elapsedMs": round(1000 * (perf_counter() - started))}
