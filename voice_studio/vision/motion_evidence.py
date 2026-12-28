"""Plan bounded native-frame measurements of stabilized local video changes."""

from bisect import bisect_left
from collections import Counter
from functools import partial
from math import isfinite
import json
from pathlib import Path
import sys

BASIS = "stabilized-local-motion"
SAMPLE_MS = 80
WINDOW_MS = 1100
MAX_WINDOWS = 16
MAX_SAMPLE_GAP_MS = 250
MAX_EVENTS = 512
MAX_REPORTED_WINDOWS = 128
MAX_CHANGE_FRACTION = .32
MIN_VALID_FRACTION = .50
COUNTERS = ("sampleCount", "pairCount", "measuredPairCount", "skippedPairs")


def motion_sample_plan(frames, cuts):
    """Pick source frames in short distributed windows and never pair across a cut."""
    if len(frames) < 2:
        return []
    stamps = [stamp for _, stamp in frames]
    start, stop = stamps[0], stamps[-1] + 1
    slots = list(range(start, stop, WINDOW_MS))
    if len(slots) > MAX_WINDOWS:
        last = len(slots) - 1
        slots = [slots[round(slot * last / (MAX_WINDOWS - 1))] for slot in range(MAX_WINDOWS)]
    boundaries = sorted(index for index in cuts if 0 < index < len(frames))
    output = []
    for window, begin in enumerate(slots):
        end = begin + WINDOW_MS
        index = bisect_left(stamps, begin)
        previous_shot, previous_stamp = None, None
        while index < len(frames) and stamps[index] < end:
            frame, stamp = frames[index]
            # Advancing past an exact cut chooses the new shot, before any pairing.
            shot = bisect_left(boundaries, index + 1)
            if previous_shot != shot or previous_stamp is None or stamp - previous_stamp >= SAMPLE_MS:
                output.append({"sourceFrame": frame, "timeMs": stamp, "window": window, "shot": shot})
                previous_shot, previous_stamp = shot, stamp
            index += 1
    return output


def empty_motion(status="unavailable"):
    """Expose unsupported and failed measurements separately from an empty measured result."""
    return {"status": status, "basis": BASIS,
            "coverage": {**dict.fromkeys(COUNTERS, 0), "windows": []},
            "events": [], "omittedEvents": 0}


def compensated_mask(previous, current, previous_gray, current_gray, buffers, *,
                     registration_scratch=None, residual_scratch=None):
    """Return local residuals on the common crop only after registration verification."""
    import cv2
    from voice_studio.vision.motion_registration import register_frames
    from voice_studio.vision.motion_residual import measure_residual

    aligned, full, valid, kernel = buffers
    if cv2.norm(previous, current, cv2.NORM_INF) == 0:
        valid.fill(0)
        return valid, "measured", None
    registration = register_frames(previous_gray, current_gray, scratch=registration_scratch)
    if registration.matrix is None:
        return None, "registration", None
    size = current.shape[1], current.shape[0]
    cv2.warpAffine(previous, registration.matrix, size, dst=aligned, flags=cv2.INTER_LINEAR)
    cv2.warpAffine(full, registration.matrix, size, dst=valid, flags=cv2.INTER_NEAREST)
    cv2.erode(valid, kernel, dst=valid, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    residual = measure_residual(aligned, current, valid, scratch=residual_scratch)
    if residual.status != "measured" or residual.valid_fraction < MIN_VALID_FRACTION:
        return None, "insufficient-overlap", None
    if residual.changed_fraction >= MAX_CHANGE_FRACTION:
        return None, "broad-change", None
    return residual.mask, "measured", registration.matrix


def contiguous_sample(previous, row):
    """Recognize pairs within one sampled window, one shot and a bounded gap."""
    return (previous is not None and row["window"] == previous["window"]
            and row["shot"] == previous["shot"]
            and 0 < row["timeMs"] - previous["timeMs"] <= MAX_SAMPLE_GAP_MS)


def measure_motion(plan, read_frame, *, mask_pair=compensated_mask):
    """Read one frame at a time and associate only verified consecutive observations."""
    import cv2
    import numpy as np
    from voice_studio.vision.motion_regions import MotionRegionTracker
    from voice_studio.vision.motion_registration import RegistrationScratch
    from voice_studio.vision.motion_residual import ResidualScratch

    result = empty_motion()
    coverage = result["coverage"]
    statuses = Counter()
    windows = []
    tracker = None
    previous = previous_gray = previous_row = buffers = None
    for index, row in enumerate(plan):
        image = read_frame(index)
        if image is None:
            if tracker is not None:
                tracker.break_segment()
            previous = previous_gray = previous_row = None
            continue
        width, height = image.shape[1], image.shape[0]
        if tracker is None:
            tracker = MotionRegionTracker(width, height)
            if mask_pair is compensated_mask:
                shape = height, width
                mask_pair = partial(mask_pair, registration_scratch=RegistrationScratch(shape),
                                    residual_scratch=ResidualScratch(shape))
            buffers = (np.empty_like(image), np.ones((height, width), np.uint8),
                       np.empty((height, width), np.uint8), np.ones((3, 3), np.uint8))
        elif image.shape != buffers[0].shape:
            raise ValueError("Motion evidence raster size changed")
        stamp = row["timeMs"]
        coverage["sampleCount"] += 1
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if contiguous_sample(previous_row, row):
            window = windows[-1]
            window["endMs"] = stamp + 1
            window["sampleCount"] += 1
            window["pairCount"] += 1
            coverage["pairCount"] += 1
            mask, status, matrix = mask_pair(previous, image, previous_gray, gray, buffers)
            statuses[status] += 1
            if mask is None:
                window["skippedPairs"] += 1
                tracker.break_segment()
            else:
                window["measuredPairCount"] += 1
                tracker.update(stamp, mask, previous_to_current=matrix)
        else:
            windows.append({**dict.fromkeys(COUNTERS, 0), "startMs": stamp, "endMs": stamp + 1, "sampleCount": 1})
            tracker.break_segment()
        previous, previous_gray, previous_row = image, gray, row
    coverage.update(measuredPairCount=statuses["measured"],
                    skippedPairs=coverage["pairCount"] - statuses["measured"],
                    skippedByReason={key: value for key, value in statuses.items() if key != "measured"},
                    windows=windows[:MAX_REPORTED_WINDOWS], windowsTruncated=len(windows) > MAX_REPORTED_WINDOWS)
    if tracker is not None:
        result["events"] = tracker.finish()
        result["omittedEvents"] = tracker.dropped
    if statuses["measured"]:
        result["status"] = "ok"
    return result


def merge_motion_window(target, batch, start, end):
    """Rebase a measured graph window and cap persisted events and coverage."""
    for key in COUNTERS:
        target["coverage"][key] += batch["coverage"][key]
    target["coverage"]["windowsTruncated"] = (target["coverage"].get("windowsTruncated", False)
        or batch["coverage"].get("windowsTruncated", False)
        or len(target["coverage"]["windows"]) + len(batch["coverage"]["windows"]) > MAX_REPORTED_WINDOWS)
    for row in batch["coverage"]["windows"]:
        left, right = start + row["startMs"], min(end, start + row["endMs"])
        if left < right and len(target["coverage"]["windows"]) < MAX_REPORTED_WINDOWS:
            target["coverage"]["windows"].append({**row, "startMs": left, "endMs": right})
    for reason, count in batch["coverage"].get("skippedByReason", {}).items():
        reasons = target["coverage"].setdefault("skippedByReason", {})
        reasons[reason] = reasons.get(reason, 0) + count
    for event in batch["events"]:
        first, last = start + event["startMs"], min(end, start + event["endMs"])
        representative = start + event["representativeMs"]
        if not first <= representative < last:
            continue
        if len(target["events"]) == MAX_EVENTS:
            target["omittedEvents"] += 1
            continue
        target["events"].append({**event, "startMs": first, "endMs": last,
                                 "representativeMs": representative})
    target["omittedEvents"] += batch["omittedEvents"]
    if batch["status"] == "ok" or target["status"] != "ok" and batch["status"] == "failed":
        target["status"] = batch["status"]


def _count(value):
    """Accept only nonnegative counters within a bounded wire range."""
    return min(value, 2_000_000_000) if type(value) is int and value >= 0 else 0


def _interval(row, duration_ms):
    """Keep a source interval inside the snapshot duration."""
    if isinstance(row, dict):
        start, end = row.get("startMs"), row.get("endMs")
        if type(start) is int and type(end) is int and 0 <= start < min(duration_ms, end):
            return start, min(duration_ms, end)
    return None


def _event(row, duration_ms):
    """Validate one normalized observation without propagating caller metadata."""
    interval = _interval(row, duration_ms)
    if interval is None:
        return None
    stamp, box = row.get("representativeMs"), row.get("box")
    if type(stamp) is not int or not interval[0] <= stamp < interval[1]:
        return None
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    if not all(type(value) in (float, int) and isfinite(value) and 0 <= value <= 1 for value in box):
        return None
    x, y, width, height = box
    if min(width, height) <= 0 or x + width > 1.000001 or y + height > 1.000001:
        return None
    count = _count(row.get("sampleCount"))
    if not count:
        return None
    return {"startMs": interval[0], "endMs": interval[1], "representativeMs": stamp, "box": list(box),
            "sampleCount": count, "evidence": "confirmed" if count >= 2 else "candidate",
            "changedPixels": _count(row.get("changedPixels"))}


def _coverage_window(row, duration_ms):
    """Preserve local coverage counts alongside an interval in source time."""
    interval = _interval(row, duration_ms)
    if interval is None:
        return None
    start, end = interval
    return {"startMs": start, "endMs": end, **{key: _count(row.get(key)) for key in COUNTERS}}


def clean_motion_report(value, duration_ms):
    """Validate optional motion evidence in a saved or imported analysis report."""
    if not isinstance(value, dict) or value.get("basis") != BASIS:
        return None
    status = value.get("status")
    if status not in ("ok", "failed", "unavailable"):
        return None
    result = empty_motion(status)
    coverage = value.get("coverage")
    if isinstance(coverage, dict):
        target = result["coverage"]
        for key in COUNTERS:
            target[key] = _count(coverage.get(key))
        skipped = coverage.get("skippedByReason")
        if isinstance(skipped, dict):
            target["skippedByReason"] = {key: _count(skipped[key]) for key in
                                        ("registration", "insufficient-overlap", "broad-change") if key in skipped}
        windows = coverage.get("windows")
        if isinstance(windows, list):
            target["windows"] = [
                window for row in windows[:MAX_REPORTED_WINDOWS]
                if (window := _coverage_window(row, duration_ms))
            ]
            target["windowsTruncated"] = (coverage.get("windowsTruncated") is True
                                           or len(windows) > MAX_REPORTED_WINDOWS)
        if status == "ok" and not target["measuredPairCount"]:
            result["status"] = "unavailable"
    elif status == "ok":
        result["status"] = "unavailable"
    rows = value.get("events")
    result["omittedEvents"] = _count(value.get("omittedEvents"))
    if result["status"] == "ok" and isinstance(rows, list):
        result["events"] = [event for row in rows[:MAX_EVENTS] if (event := _event(row, duration_ms))]
        result["omittedEvents"] += max(0, len(rows) - MAX_EVENTS)
        result["events"].sort(key=lambda event: (event["startMs"], event["representativeMs"]))
    return result


def main():
    """Read the private sample plan and emit one JSON result in the vision runtime."""
    import cv2

    folder = Path(sys.argv[1])
    plan = json.loads((folder / "plan.json").read_bytes())
    cv2.setNumThreads(0)
    from voice_studio.vision.frame_pool import read_frame, scene_frame_scope
    with scene_frame_scope(folder, single_pass=True):
        result = measure_motion(plan, lambda index: read_frame(folder / f"{index:04}.png", cv2))
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
