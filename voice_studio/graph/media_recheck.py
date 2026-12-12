"""Recheck one bounded graph region on distinct source frames, preserving conflicting evidence."""

from fractions import Fraction
from math import isfinite
from pathlib import Path
import re
import subprocess

from voice_paths import temporary_directory
from voice_studio.graph.media_graph_frame import FRAME_SLOT, image_dimensions, time_argument
from voice_studio.graph.media_graph_interval_frames import FRAME_PTS, TIME_BASE
from voice_studio.graph.media_graph_store import checked_source
from voice_studio.speech.media_transcript import FORMATS
from voice_studio.vision.video_activity_chunks import iou
from voice_studio.vision.video_revolver import VISION, run_worker


def validate_region(region):
    """Require a finite, nonempty normalized XYWH rectangle inside the source."""
    if not isinstance(region, list) or len(region) != 4 or not all(
        type(value) in (float, int) and 0 <= value <= 1 and isfinite(value) for value in region
    ):
        raise ValueError("Укажи область [x, y, ширина, высота] в долях кадра.")
    left, top, width, height = region
    if width <= 0 or height <= 0 or left + width > 1.000001 or top + height > 1.000001:
        raise ValueError("Область должна находиться внутри кадра.")


def shot_window(store, snapshot_id, stamp, duration):
    """Restrict the recheck to a known shot; otherwise mark boundaries as unknown."""
    with store.database(snapshot_id) as database:
        shot = database.execute("""
            SELECT id,start_ms,end_ms FROM nodes WHERE kind='shot' AND start_ms<=? AND end_ms>?
            ORDER BY start_ms DESC,seq DESC LIMIT 1
        """, (stamp, stamp)).fetchone()
    return (shot[0], max(0, shot[1]), min(duration, shot[2])) if shot else (None, 0, duration)


def decode_crops(source, folder, times, end_ms, region, *, max_side=768, rounded_times=()):
    """Decode sorted ms requests. Saved rounded PTS may start half a millisecond earlier."""
    crossings = []
    thresholds = {}
    for stamp in times:
        offset = -500 if stamp in rounded_times else 0
        seconds = time_argument(stamp, offset)
        thresholds[stamp] = Fraction(stamp * 1000 + offset, 1000)
        crossings.append(f"gte(t,{seconds})*(isnan(prev_t)+lt(prev_t,{seconds}))")
    seek = max(0, times[0] - 1)
    left, top, width, height = region
    # Only the clock is used. Avoid checksumming full-resolution planes before cropping.
    filters = (f"select='lt(t,{time_argument(end_ms)})*({'+'.join(crossings)})',showinfo=checksum=0,"
               f"crop=w=max(1\\,min(iw-floor(iw*{left})\\,round(iw*{width})))"
               f":h=max(1\\,min(ih-floor(ih*{top})\\,round(ih*{height})))"
               f":x=floor(iw*{left}):y=floor(ih*{top}):exact=1,"
               f"scale='min(iw,{max_side})':'min(ih,{max_side})':force_original_aspect_ratio=decrease,setsar=1")
    command = [
        "ffmpeg", "-hide_banner", "-v", "info", "-nostdin", "-copyts", "-start_at_zero",
        "-ss", time_argument(seek), "-t", time_argument(end_ms - seek),
        "-protocol_whitelist", "file,pipe", "-format_whitelist", FORMATS,
        "-max_pixels", "67108864", "-threads", "2", "-i", str(source),
        "-map", "0:v:0", "-an", "-sn", "-filter_threads", "1", "-vf", filters,
        "-frames:v", str(len(times)), "-fps_mode", "passthrough", "-pix_fmt", "rgb24",
        "-threads:v", "2" if len(times) > 1 else "1", "crop-%02d.png",
    ]
    try:
        log = subprocess.run(command, cwd=folder, capture_output=True, check=True,
                             timeout=15).stderr.decode("utf-8", "replace")
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError("Не удалось извлечь область видео.") from error
    base = TIME_BASE.search(log)
    if base is None or int(base[2]) <= 0:
        raise ValueError("Нет временной шкалы кадров.")
    clock = Fraction(int(base[1]), int(base[2]))
    frames, paths = [], []
    previous_ms = -1
    for index, timestamp in FRAME_PTS.findall(log):
        actual_ms = int(timestamp) * clock * 1000
        if not previous_ms < actual_ms < end_ms:
            continue
        path = folder / f"crop-{int(index) + 1:02d}.png"
        matched = [stamp for stamp in times if previous_ms < thresholds[stamp] <= actual_ms]
        previous_ms = actual_ms
        if matched:
            paths.append(path)
            frames.append({"requestedMs": matched, "actualMs": float(actual_ms), "sourcePts": int(timestamp),
                           "sourceTimeBase": str(clock), "imageIndex": len(paths) - 1})
    return frames, paths


def observations(paths, mode):
    """Load optional vision dependencies in the existing worker, retaining crops on failure."""
    try:
        return run_worker("voice_studio.graph.media_recheck_worker", [mode, *paths], [VISION], timeout=55)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
        return {"engines": {"vision": "unavailable"}, "results": [{} for path in paths]}


def overlapping_labels(items, field):
    """Report different readings covering at least half the same area by IoU."""
    conflicts = []
    for index, item in enumerate(items):
        if "box" not in item:
            continue
        for other in items[:index]:
            if "box" not in other or item[field].casefold() == other[field].casefold():
                continue
            if iou(item["box"], other["box"]) >= .5:
                conflicts.append([item[field], other[field]])
    return conflicts


def repeated_readings(frames):
    """Group words at matching locations without changing decimal punctuation or raw readings."""
    groups = []
    for frame in frames:
        index = frame["imageIndex"]
        for line in frame.get("ocr", []):
            if "box" not in line:
                continue
            text = line["text"]
            if any(char.isdigit() for char in text):
                key = " ".join(text.casefold().split())
            else:
                key = " ".join(re.findall(r"\w+", text.casefold()))
            if not key:
                continue
            for group in groups:
                if key == group["normalized"] and iou(line["box"], group["anchorBox"]) >= .5:
                    if index not in group["imageIndices"]:
                        group["imageIndices"].append(index)
                        group["variants"].append(text)
                    break
            else:
                groups.append({"normalized": key, "anchorBox": line["box"], "imageIndices": [index],
                               "variants": [text]})
    return [group for group in groups if len(group["imageIndices"]) >= 2]


def agreement(frames, kind):
    """Count each reading once per distinct frame, separating changes from repeated sets."""
    labels = {}
    seen_sets = []
    overlaps = []
    field = "text" if kind == "ocr" else "label"
    for frame in frames:
        if kind not in frame:
            continue
        conflicts = overlapping_labels(frame[kind], field)
        if conflicts:
            overlaps.append({"imageIndex": frame["imageIndex"], "pairs": conflicts[:10]})
        seen = set()
        for item in frame[kind]:
            label = " ".join(item[field].casefold().split())
            if label and label not in seen:
                labels.setdefault(label, []).append(frame["imageIndex"])
                seen.add(label)
        if seen:
            seen_sets.append(seen)
    if overlaps:
        state = "conflict"
    elif not seen_sets:
        state = "empty" if any(kind in frame for frame in frames) else "unavailable"
    elif len(seen_sets) == 1:
        state = "single"
    elif all(values == seen_sets[0] for values in seen_sets):
        state = "agreement"
    else:
        state = "conflict"
    review = {"status": state, "imagesByLabel": labels, "nonEmptyFrames": len(seen_sets),
              "overlappingLabels": overlaps}
    if kind == "ocr":
        review["repeatedReadings"] = repeated_readings(frames)
    return review


def recheck_region(store, snapshot_id, at_ms=None, region=None, node_id=None, mode="both", step_ms=80,
                   frame_count=3, *, window=None):
    """Return timed PNGs, raw re-reads and repeated labels without changing the source graph."""
    if (mode not in ("ocr", "objects", "both") or type(step_ms) is not int or not 1 <= step_ms <= 400
            or type(frame_count) is not int or frame_count not in (1, 3, 5)):
        raise ValueError("Укажи режим ocr/objects/both, 1, 3 или 5 кадров и шаг 1–400 мс.")
    if node_id is not None and (at_ms is not None or region is not None):
        raise ValueError("Укажи ID узла или таймкод с областью.")
    meta, stamp, context = store.frame_context(snapshot_id, at_ms, node_id)
    original = None
    if node_id is not None:
        if not context.get("targetObservationId"):
            raise ValueError("У этого узла нет измеренной рамки.")
        region = context["boxes"][0]["box"]
        original = {"observationId": context["targetObservationId"], "label": context["boxes"][0]["label"]}
    validate_region(region)
    shot_id, start, end = shot_window(store, snapshot_id, stamp, meta["durationMs"])
    if window is not None:
        start, end = max(start, window[0]), min(end, window[1])
        if not start <= stamp < end:
            raise ValueError("Область вне интервала проверки.")
    offsets = range(-(frame_count // 2), frame_count // 2 + 1)
    times = [stamp + step_ms * offset for offset in offsets if start <= stamp + step_ms * offset < end]
    source = checked_source(meta["source"])
    with temporary_directory(prefix="region-check-") as folder:
        if not FRAME_SLOT.acquire(blocking=False):
            raise ValueError("Извлечение из исходника занято другим запросом.")
        try:
            rounded = [stamp] if stamp > start and (node_id or window) else []
            frames, paths = decode_crops(source, Path(folder), times, min(end, times[-1] + 400), region,
                                         rounded_times=rounded)
        finally:
            FRAME_SLOT.release()
        if not frames:
            raise ValueError("В выбранном окне нет кадров для проверки.")
        images = [path.read_bytes() for path in paths]
        for frame, image in zip(frames, images):
            frame["width"], frame["height"] = image_dimensions(image)
        measured = observations(paths, mode)
    checked_source(meta["source"])
    for frame, values in zip(frames, measured["results"], strict=True):
        frame.update(values)
    kinds = ("ocr", "objects") if mode == "both" else (mode,)
    matched = {time for frame in frames for time in frame["requestedMs"]}
    return {"snapshotId": snapshot_id, "atMs": stamp, "nodeId": node_id, "original": original,
            "region": region, "shotId": shot_id, "mode": mode, "frames": frames,
            "basis": "Fixed crop, first PTS at or after request (saved center allows 0.5 ms rounding). "
                     "Boxes relative to crop. "
                     "Agreement compares non-empty label sets, not identity or persistence.",
            "outsideWindow": frame_count - len(times), "unavailableMs": sorted(set(times) - matched),
            "engines": measured["engines"], "review": {kind: agreement(frames, kind) for kind in kinds}}, images
