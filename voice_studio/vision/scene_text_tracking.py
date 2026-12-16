"""Bounded native-frame follow-up of verified text in ordinary video."""

from collections import defaultdict
import logging
from pathlib import Path
import subprocess
from time import perf_counter

from voice_studio.core.analysis_cancel import AnalysisCancelled
from voice_studio.mods import ModError
from voice_studio.vision.frame_pool import read_frame
from voice_studio.vision.scene_sampling import evenly_spaced

STEP_MS = 60
FOLLOW_MS = 1580
MAX_WINDOW_MS = 2600
MAX_WINDOWS = 6
MAX_RECHECKS = 8
DECODE_SECONDS = 14


def followup_windows(anchors, shot_bounds):
    """Cover successful OCR times without joining separate shots or distant anchors."""
    windows = []
    for stamp, shot in sorted(anchors.items()):
        end = min(stamp + FOLLOW_MS, shot_bounds.get(shot, stamp + FOLLOW_MS))
        if end <= stamp:
            continue
        if windows and windows[-1]["shot"] == shot and stamp <= windows[-1]["endMs"]:
            previous = windows[-1]
            if end - previous["startMs"] <= MAX_WINDOW_MS:
                previous["endMs"] = end
                continue
        windows.append({"startMs": stamp, "endMs": end, "shot": shot})
    return evenly_spaced(windows, MAX_WINDOWS)


def shot_ends(clock):
    """A shot's exclusive end is the first measured frame of the next shot."""
    bounds = {}
    previous = None
    for shot, stamp, _ in clock:
        if previous is not None and shot != previous:
            bounds[previous] = stamp
        previous = shot
    return bounds


def decode_followup(folder, windows, native, bounds):
    """Seek to a few short native windows and return a sorted, source-local sample map."""
    from voice_studio.vision.track_clarity import decode_window

    samples = {}
    offset = native.get("offsetMs", 0)
    deadline = perf_counter() + DECODE_SECONDS
    failures = 0
    for index, window in enumerate(windows):
        remaining = deadline - perf_counter()
        if remaining <= 0:
            failures += len(windows) - index
            break
        shot = window["shot"]
        end = window["endMs"]
        cut = bounds.get(shot)
        absolute = {"startMs": window["startMs"] + offset, "endMs": end + offset}
        try:
            frames = decode_window(native["source"], native["formats"], folder, absolute, index,
                                   min(5, remaining), max_side=960, max_frames=48, min_step_ms=STEP_MS)
        except (OSError, ValueError, subprocess.SubprocessError):
            failures += 1
            continue
        if not frames:
            failures += 1
        for absolute_ms, name in frames:
            stamp = absolute_ms - offset
            if cut is None or stamp < cut:
                samples[stamp] = (shot, folder / name)
        # The measured shot boundary can close a nearby track without decoding across it.
        if cut is not None and end == cut:
            samples.setdefault(cut, (shot + 1, None))
    return samples, failures


def text_key(text):
    """Ignore OCR punctuation noise while requiring the same letters and digits."""
    return "".join(char for char in text.casefold() if char.isalnum())


def recheck_candidates(samples, tracks):
    """Share overlapping retry jobs and distribute the small OCR budget over time."""
    candidates = defaultdict(list)
    for track in tracks:
        if track.get("endReason") not in ("ocr-recheck-due", "appearance-lost", "tracking-uncertain"):
            continue
        when = track.get("verificationDueMs")
        if type(when) is not int or when not in samples or not track.get("observations"):
            continue
        _, path = samples[when]
        if path is None:
            continue
        box = track.get("verificationBox") or track["observations"][-1]["box"]
        key = when, tuple(round(value, 2) for value in box)
        candidates[key].append((track, box))
    return evenly_spaced(sorted(candidates.items()), MAX_RECHECKS)


def run_rechecks(folder, samples, tracks, recognize, cv2):
    """Read at most one crop per doubtful track and retain only direct confirmations."""
    from voice_studio.vision.frame_change_recognition import recognition_bounds
    from voice_studio.vision.scene_objects import iou

    jobs = []
    owners = {}
    for (when, _), related in recheck_candidates(samples, tracks):
        image = read_frame(samples[when][1], cv2)
        if image is None:
            continue
        box = related[0][1]
        height, width = image.shape[:2]
        # Search around the last patch; a whole re-read is not needed for a known text line.
        left, top, right, bottom = recognition_bounds(box, width, height)
        if right - left < 24 or bottom - top < 12:
            continue
        file = folder / f"text-recheck-{len(jobs):02d}.jpg"
        if not cv2.imwrite(str(file), image[top:bottom, left:right], [cv2.IMWRITE_JPEG_QUALITY, 94]):
            continue
        slot = len(jobs)
        owners[slot] = related
        region = left / width, top / height, (right - left) / width, (bottom - top) / height
        jobs.append((slot, file, region, right - left, bottom - top))

    if not jobs:
        return {}, [], {}
    try:
        reads, status = recognize(jobs, line_limit=6)
    except AnalysisCancelled:
        raise
    except (OSError, ValueError, ModError, RuntimeError, subprocess.SubprocessError):
        reads, status = {}, {"status": "failed"}
    confirmations, checks = defaultdict(list), []
    for slot, *_ in jobs:
        for track, expected in owners[slot]:
            when = track["verificationDueMs"]
            match = next((line for line in reads.get(slot, ()) if
                          text_key(line["text"]) == text_key(track["text"]) and iou(line["box"], expected) > .15), None)
            checks.append({"readingMs": track["readingMs"], "text": track["text"], "timeMs": when,
                           "reason": track["endReason"], "confirmed": match is not None})
            if match and match not in confirmations[when]:
                confirmations[when].append(match)
    return confirmations, checks, {"ocrCrops": len(jobs), "ocrStatuses": status}


def measure_text_tracks(folder, request, anchors, readings, frame_paths, recognize, cv2):
    """Measure continued visibility while keeping new OCR facts separate from frame OCR."""
    from voice_studio.vision.video_text_continuation import continue_text_tracks

    started = perf_counter()
    native, clock = request.get("nativeCheckSource"), request.get("scrollClock", ())
    if not native or not anchors:
        return {"status": "no-anchors", "tracks": []}
    bounds = shot_ends(clock)
    work = folder / "video-text-tracks"
    work.mkdir(exist_ok=True)
    windows = followup_windows(anchors, bounds)
    samples, failures = decode_followup(work, windows, native, bounds)
    for stamp, shot in anchors.items():
        if any(window["shot"] == shot and window["startMs"] <= stamp < window["endMs"] for window in windows):
            samples.setdefault(stamp, (shot, frame_paths.get(stamp)))

    plan = [{"timeMs": stamp, "shot": shot} for stamp, (shot, _) in sorted(samples.items())]

    def load_gray(sample):
        """Use the already decoded native frames without keeping a scene-sized image buffer."""
        path = samples[sample["timeMs"]][1]
        if path is None:
            return None
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            return None
        scale = 960 / max(image.shape)
        if scale < 1:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return image

    scoped = {stamp: readings[stamp] for stamp in samples if stamp in anchors and readings.get(stamp)}
    tracks = continue_text_tracks(plan, scoped, load_gray, shot_bounds=bounds)
    additions, checks, costs = run_rechecks(work, samples, tracks, recognize, cv2)
    if additions:
        confirmed = {**scoped, **additions}
        for stamp in additions.keys() & scoped.keys():
            confirmed[stamp] = [*scoped[stamp], *additions[stamp]]
        tracks = continue_text_tracks(plan, confirmed, load_gray, shot_bounds=bounds)
    for track in tracks:
        if track.get("endReason") == "appearance-lost":
            # The full patch can disappear before the last clipped glyph leaves the frame.
            track["patchLostByMs"] = track.pop("firstMissingMs", None)
            track["endMs"] = None
    return {"status": "partial" if failures or costs.get("ocrStatuses", {}).get("status") == "failed" else "ok",
            "tracks": tracks, "verification": checks, "windows": len(windows), "decodeFailures": failures,
            "anchorFrames": len(scoped), "availableAnchors": len(anchors),
            "followupFrames": sum(path is not None and stamp not in anchors for stamp, (_, path) in samples.items()),
            "ocrCrops": 0, **costs, "elapsedMs": round((perf_counter() - started) * 1000)}


def read_scene_text_tracks(folder, request, frames, readings, frame_paths, recognize, cv2):
    """Protect normal scene results when optional native follow-up is unavailable."""
    anchors = {row["timeMs"]: row["shot"] for row in frames if readings.get(row["timeMs"])}
    try:
        return measure_text_tracks(folder, request, anchors, readings, frame_paths, recognize, cv2)
    except (OSError, ValueError, ModError, cv2.error, subprocess.SubprocessError):
        logging.getLogger(__name__).exception("Video text continuation failed")
        return {"status": "failed", "tracks": []}
