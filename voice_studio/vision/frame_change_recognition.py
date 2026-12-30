"""Read the contents of selected frame-change crops without inventing objects."""

from bisect import bisect_left
from collections import defaultdict
from functools import lru_cache
from math import ceil, floor
import os
import subprocess
from time import perf_counter

from voice_studio.vision import track_ocr
from voice_studio.vision.frame_pool import read_frame
from voice_studio.vision.frame_change_pulses import MAX_PRIORITY_REGIONS, priority_score
from voice_studio.vision.scene_ocr_reuse import merge_statuses, scene_ocr_scope


def recognition_bounds(box, width, height):
    """Add a small context margin without leaving the decoded source frame."""
    x, y, w, h = box
    return (max(0, floor((x - .12 * w) * width)), max(0, floor((y - .12 * h) * height)),
            min(width, ceil((x + 1.12 * w) * width)), min(height, ceil((y + 1.12 * h) * height)))


def context_bounds(region, width, height):
    """Include neighboring letters, list entries and controls in the OCR crop only."""
    x, y, w, h = region["box"]
    if "changeScore" in region:
        # The changed glyph can be the last character of a word.
        pad_x = min(.35 * width, max(.12 * width, 3 * h * height))
        # A large last digit may be separated from the rest of its label by
        # several character widths. Read the row across the whole panel.
        if h >= .125:
            pad_x = width
        pad_y = min(.12 * height, 1.5 * h * height)
    else:
        pad_x = max(.09, .34 * w) * width
        pad_y = max(.12, .55 * h) * height
    return (max(0, floor(x * width - pad_x)), max(0, floor(y * height - pad_y)),
            min(width, ceil((x + w) * width + pad_x)), min(height, ceil((y + h) * height + pad_y)))


def near_edit(line, box):
    """Exclude adjacent labels from typed edits and stray glyphs from expanded context."""
    x, y, w, h = box
    left, top, width, height = line["box"]
    return (top < y + h and top + height > y and
            left < x + w + h and left + width > x - h)


def read_batch(recognize, jobs, **options):
    """Keep detector evidence and the other batch usable when OCR fails."""
    try:
        return recognize(jobs, **options)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
        return {}, {"status": "failed"}


def priority_readings(recognize, jobs, regions, detector_runs):
    """Give short events a private, measured allowance even after normal OCR stops."""
    from voice_studio.vision.scene_ocr import ISOLATED_LINE_MODE

    with scene_ocr_scope(limit=MAX_PRIORITY_REGIONS, reuse=True, reserve=0) as budget:
        lines, statuses = read_batch(recognize, jobs, line_limit=12, page_mode=ISOLATED_LINE_MODE,
                                     keep_numbers=True)
    readings = {}
    for index, region in regions.items():
        selected = []
        for line in lines.get(index, ()):
            single = sum(c.isalnum() for c in line["text"]) == 1
            if ("changeScore" in region or single) and not near_edit(line, region["box"]):
                continue
            # Small icons beside a long menu item often look like isolated letters.
            if single and line["box"][2] < .10 * region["box"][2]:
                continue
            selected.append(line)
        readings[index] = selected[:6]
    return readings, statuses, {"limit": MAX_PRIORITY_REGIONS, **budget.summary(), "detectorRuns": detector_runs}


def persistent_crop(samples, stamp, box, rasters):
    """Find a settled crop that still matches a later check on the same shot."""
    import cv2
    import numpy as np

    slot = bisect_left(samples, (stamp + 130, -1))
    if slot >= len(samples) or samples[slot][0] > stamp + 445:
        return None
    settled, location = samples[slot]

    def patch(index):
        """Sample a fixed crop on a shared low-resolution coordinate grid."""
        raster = rasters(index)
        if raster is None:
            return None
        x, y, w, h = box
        return raster[round(y * 192):round((y + h) * 192), round(x * 192):round((x + w) * 192)]

    reference = patch(location)
    if reference is None or not reference.size:
        return None
    earlier_index = bisect_left(samples, (stamp - 220, -1)) - 1
    if earlier_index >= 0 and samples[earlier_index][0] >= stamp - 800:
        earlier = patch(samples[earlier_index][1])
        if earlier is not None and np.mean(cv2.absdiff(reference, earlier).max(axis=2) < 24) >= .72:
            return None
    checked = settled
    while checked < settled + 2100:
        next_slot = bisect_left(samples, (checked + 175, -1))
        if next_slot >= len(samples):
            break
        next_stamp, index = samples[next_slot]
        if next_stamp - checked > 620 or next_stamp > settled + 2400:
            break
        future = patch(index)
        if future is None or np.mean(cv2.absdiff(reference, future).max(axis=2) < 24) < .72:
            break
        checked = next_stamp
    return (settled, location, checked) if checked > settled else None


def crop_witness(sample, region, location, per_shot, fixed_clock, raster):
    """Use a proven short event's own frame or the normal persistence check."""
    stamp = sample["timeMs"]
    if region.get("transient") is True:
        end = region.get("sampleEndMs")
        if (type(end) is int and 0 < end - stamp <= 500
                and region.get("eventRole") in ("onset", "peak")):
            return stamp, location, end
        return None
    clock = per_shot if region.get("supplemental") else fixed_clock
    return persistent_crop(clock[sample["shot"]], stamp, region["box"], raster)


def recognize_change_regions(detector, samples, folder, *, recognize):
    """Run detection and bounded OCR batches using exact frame and region indices."""
    import cv2
    from voice_studio.vision.scene_objects import STRONG_SCORE, containing_fraction

    started = perf_counter()
    jobs, rows = [], []
    priority_jobs, priority_regions = [], {}
    priority_runs = 0
    unified = track_ocr.enabled()
    runs = detector.model_runs if detector else 0
    per_shot = defaultdict(list)
    fixed_clock = defaultdict(list)
    for index, sample in enumerate(samples):
        shot, stamp = sample["shot"], sample["timeMs"]
        per_shot[shot].append((stamp, index))
        if not sample.get("supplementalOnly"):
            fixed_clock[shot].append((stamp, index))

    @lru_cache(maxsize=24)
    def raster(index):
        """Decode small comparison images once for neighboring requests."""
        image = cv2.imread(str(folder / f"{index:04}.jpg"), cv2.IMREAD_REDUCED_COLOR_4)
        return cv2.resize(image, (192, 192)) if image is not None else None

    # Pilot OCR can exhaust its reserve mid-batch. Prioritize short returns
    # without changing the frame indices used to decode crops and attach results.
    requests = [(index, sample, region) for index, sample in enumerate(samples)
                for region in sample.get("changeRecognitionRegions") or ()]
    requests.sort(key=lambda item: priority_score(item[2]), reverse=True)
    for ordinal_in_plan, sample, region in requests:
        priority = unified and priority_score(region) > 0
        if priority and len(priority_regions) >= MAX_PRIORITY_REGIONS:
            continue
        box = region["box"]
        evidence = crop_witness(sample, region, ordinal_in_plan, per_shot, fixed_clock, raster)
        if evidence is None:
            continue
        stamp, location, until = evidence
        image = read_frame(folder / f"{location:04}.jpg", cv2)
        if image is None:
            continue
        height, width = image.shape[:2]
        bounds = recognition_bounds(box, width, height)
        x, y, right, bottom = context_bounds(region, width, height) if priority else bounds
        row = {"sourceFrame": sample["sourceFrame"], "index": region["index"],
               "objects": [], "text": [], "status": "unclassified",
               "sampleTimeMs": stamp, "verifiedUntilMs": until}
        if region.get("transient") is True:
            row["evidenceBasis"] = "transient-frame"
            row["eventRole"] = region["eventRole"]
        if detector:
            try:
                objects = [item for item in detector.detect_region(image, bounds)
                           if item["score"] >= STRONG_SCORE
                           and containing_fraction(box, item["box"]) >= .45]
                row["objects"] = sorted(objects, key=lambda item: -item["score"])[:3]
            except (cv2.error, KeyError, ValueError):
                row["detectorStatus"] = "failed"
        ordinal = len(rows)
        rows.append(row)
        if priority:
            priority_regions[ordinal] = region
            priority_runs = detector.model_runs - runs if detector else 0
        file = folder / f"change-ocr-{ordinal:03}.jpg"
        crop = image[y:bottom, x:right]
        if cv2.imwrite(str(file), crop):
            normalized = (x / width, y / height, (right - x) / width, (bottom - y) / height)
            job = (ordinal, file, normalized, right - x, bottom - y)
            if priority:
                row["cropBox"] = list(normalized)
                priority_jobs.append(job)
            else:
                jobs.append(job)
    extra = {}
    if priority_regions:
        readings, ocr, extra["priority"] = priority_readings(
            recognize, priority_jobs, priority_regions, priority_runs,
        )
        if jobs:
            regular, statuses = read_batch(recognize, jobs, line_limit=6)
            readings.update(regular)
            merge_statuses(ocr, statuses)
    else:
        readings, ocr = read_batch(recognize, jobs, line_limit=6)
    for index, row in enumerate(rows):
        row["text"] = readings.get(index, [])
        if row["text"] or row["objects"]:
            row["status"] = "recognized"
    return {"regions": rows, "ocr": ocr, "ocrCrops": len(jobs) + len(priority_jobs), **extra,
            "detectorRuns": detector.model_runs - runs if detector else 0, "candidatesChecked": len(requests),
            "elapsedMs": round((perf_counter() - started) * 1000)}


def attach_change_recognition(report, measured):
    """Attach only exact frame-and-region matches to the raw measurement layer."""
    lookup = {(row["sourceFrame"], row["index"]): row for row in measured.get("regions", ())}
    for row in report.get("rows", ()):
        for index, region in enumerate(row["regions"]):
            if facts := lookup.get((row["sourceFrame"], index)):
                keys = ("status", "text", "objects", "sampleTimeMs", "verifiedUntilMs", "evidenceBasis", "eventRole", "cropBox")
                region["recognition"] = {key: facts[key] for key in keys if key in facts}
    report["recognition"] = {key: value for key, value in measured.items() if key != "regions"}
    report["recognition"]["reviewedRegions"] = len(lookup)
