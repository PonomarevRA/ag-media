"""Compare measured boxes from two source-mode character reports."""

import re

from voice_studio.vision.character_track_service import MAX_PROFILE_VIEWS, MAX_SCAN_FRAMES
from voice_studio.vision.track_clarity_plan import normalized_box, overlap

COORDINATE_SPACE = "normalized-oriented-video"
MEASURED_BASES = {"profile-reidentified", "face-profile-reidentified"}
MAX_REPORT_ROWS = MAX_SCAN_FRAMES + MAX_PROFILE_VIEWS + 1
MAX_COMPARE_PAGE = 200
DUPLICATE_IOU = .5


def _integer(value, minimum=0):
    """Check a source timestamp or counter without coercing strings and booleans."""
    return type(value) is int and value >= minimum


def _scan_clock(report, side):
    """Read the report's scan boundaries and validate its aggregate timing metadata."""
    scan = report.get("scan")
    if not isinstance(scan, dict):
        raise ValueError(f"{side} report must include the source scan clock.")
    start, end, step, count = (scan.get(key) for key in ("startMs", "endMs", "stepMs", "sampledFrames"))
    if not all((_integer(start), _integer(end), _integer(step, 1), _integer(count))) or end <= start:
        raise ValueError(f"{side} report has an invalid source scan clock.")
    first, last = scan.get("firstSampleMs"), scan.get("lastSampleMs")
    if count > MAX_SCAN_FRAMES or (count and not (
            _integer(first) and _integer(last) and start <= first <= last < end
            and (first == last) == (count == 1))) or (not count and (first is not None or last is not None)):
        raise ValueError(f"{side} report has invalid sampled-frame coverage.")
    return {"startMs": start, "endMs": end, "stepMs": step, "sampledFrames": count,
            "firstSampleMs": first, "lastSampleMs": last}


def _measured_boxes(report, clock, side):
    """Validate bounded, unique source PTS rows and skip the seeded anchor observations."""
    rows = report.get("samples")
    if not isinstance(rows, list) or len(rows) > MAX_REPORT_ROWS:
        raise ValueError(f"{side} report must have at most {MAX_REPORT_ROWS} samples.")
    times, boxes = set(), {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"{side} report has an invalid sample.")
        stamp, basis = row.get("timeMs"), row.get("basis")
        box = normalized_box(row.get("box"))
        if (not _integer(stamp) or not clock["startMs"] <= stamp < clock["endMs"]
                or stamp in times or box is None or box[2] * box[3] == 0):
            raise ValueError(f"{side} report has an invalid or duplicate sample timestamp or box.")
        times.add(stamp)
        if basis == "anchor":
            continue
        if (not isinstance(basis, str) or basis not in MEASURED_BASES or not clock["sampledFrames"]
                or not clock["firstSampleMs"] <= stamp <= clock["lastSampleMs"]):
            raise ValueError(f"{side} report has a sample without source-frame evidence.")
        boxes[stamp] = box
    if len(boxes) > clock["sampledFrames"]:
        raise ValueError(f"{side} report has more measurements than sampled frames.")
    return boxes


def _read_track(report, side):
    """Read the source binding and positive measured boxes from an existing report."""
    if not isinstance(report, dict) or report.get("coordinateSpace") != COORDINATE_SPACE:
        raise ValueError(f"{side} report must use normalized-oriented-video coordinates.")
    profile = report.get("profile")
    if not isinstance(profile, dict):
        raise ValueError(f"{side} report must come from media_track_character source mode.")
    profile_id, kind, digest = (profile.get(key) for key in ("id", "kind", "sourceSha256"))
    if (not isinstance(profile_id, str) or not re.fullmatch(r"[a-f0-9]{24}", profile_id)
            or kind not in ("appearance", "face")
            or not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest)):
        raise ValueError(f"{side} report has an invalid source digest or profile.")
    clock = _scan_clock(report, side)
    boxes = _measured_boxes(report, clock, side)
    return digest, {"id": profile_id, "kind": kind}, clock, boxes


def _common_window(left, right, start, end):
    """Use a requested half-open source interval contained in both scan ranges."""
    earliest, latest = max(left["startMs"], right["startMs"]), min(left["endMs"], right["endMs"])
    start = earliest if start is None else start
    end = latest if end is None else end
    if not (_integer(start) and _integer(end) and earliest <= start < end <= latest):
        raise ValueError("Comparison interval must be within the shared source scan range.")
    return start, end


def compare_character_tracks(left, right, *, mode="ab", start_ms=None, end_ms=None, limit=50, offset=0):
    """Join measured boxes on exact source milliseconds without interpolating either track."""
    if mode not in ("ab", "co-visibility"):
        raise ValueError("Comparison mode must be ab or co-visibility.")
    if not (_integer(limit, 1) and limit <= MAX_COMPARE_PAGE and _integer(offset)):
        raise ValueError(f"Comparison page needs limit 1–{MAX_COMPARE_PAGE} and a nonnegative offset.")
    digest, left_profile, left_scan, left_boxes = _read_track(left, "left")
    other_digest, right_profile, right_scan, right_boxes = _read_track(right, "right")
    if digest != other_digest:
        raise ValueError("Character reports must have the same source SHA-256.")
    if mode == "ab" and left_profile != right_profile:
        raise ValueError("A/B comparison needs the same profile ID and kind on both sides.")
    if mode == "co-visibility" and left_profile["id"] == right_profile["id"]:
        raise ValueError("Co-visibility comparison needs different profile IDs.")
    start, end = _common_window(left_scan, right_scan, start_ms, end_ms)
    left_times = {time for time in left_boxes if start <= time < end}
    right_times = {time for time in right_boxes if start <= time < end}
    shared = left_times & right_times
    ious = {time: overlap(left_boxes[time], right_boxes[time]) for time in shared}
    duplicates = {time for time, iou in ious.items() if mode == "co-visibility" and iou >= DUPLICATE_IOU}
    times = sorted(left_times | right_times if mode == "ab" else shared)
    rows = [{"timeMs": time, "leftBox": left_boxes.get(time), "rightBox": right_boxes.get(time),
             "iou": round(ious[time], 6) if time in ious else None,
             "potentialDuplicateGeometry": time in duplicates} for time in times[offset:offset + limit]]
    summary = {"leftMeasurements": len(left_times), "rightMeasurements": len(right_times),
               "sharedMeasurements": len(shared), "onlyLeft": len(left_times - right_times),
               "onlyRight": len(right_times - left_times), "potentialDuplicateGeometry": len(duplicates)}
    return {"mode": mode, "sourceSha256": digest, "coordinateSpace": COORDINATE_SPACE,
            "leftProfile": left_profile, "rightProfile": right_profile,
            "window": {"startMs": start, "endMs": end},
            "leftScan": left_scan, "rightScan": right_scan, "scanMetadataMatch": left_scan == right_scan,
            "counts": summary, "duplicateIouThreshold": DUPLICATE_IOU if mode == "co-visibility" else None,
            "rows": rows, "totalRows": len(times),
            "nextOffset": offset + limit if offset + limit < len(times) else None,
            "basis": "exact-source-pts-measured-boxes",
            "limits": "The reports do not carry every sampled PTS. Measurements only on one side and "
                      "matching scan metadata do not establish absence or identical coverage. "
                      "Box overlap is geometric evidence and cannot establish identity."}
