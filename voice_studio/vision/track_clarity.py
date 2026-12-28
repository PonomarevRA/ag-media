"""Decode short native windows for optional late-to-early track refinement."""

import json
import logging
from pathlib import Path
import re
import subprocess
from time import perf_counter

from voice_paths import temporary_directory
from voice_studio.core.analysis_cancel import run_analysis_process
from voice_studio.core.analysis_stages import queued_stage_slot
from voice_studio.vision.track_clarity_plan import tracking_plan
from voice_studio.vision.video_revolver import VISION, VISUAL_SLOT, run_worker
from voice_studio.vision.scene.selection import scene_source_inputs

FRAME_CLOCK = re.compile(r"\bn:\s*(\d+)\s+pts:\s*-?\d+\s+pts_time:\s*(-?[\d.]+)")
MILLISECOND_CLOCK = re.compile(r"\bn:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:")
MAX_WINDOW_MS = 760
ANCHOR_TAIL_MS = 55
TEXT_TAIL_MS = 245
MAX_DECODE_SECONDS = 32


def windows_for(plan):
    """Merge overlapping short requests on the same shot without crossing its upper bound."""
    windows = []
    for item in plan:
        start = item["earliestMs"]
        tail = TEXT_TAIL_MS if item["kind"] == "text" else ANCHOR_TAIL_MS
        observations = item.get("measuredBoxes") or ()
        last = max(item["anchorMs"], observations[-1][0]) if observations else item["anchorMs"]
        end = min(item["stopMs"], last + tail)
        if end <= start:
            continue
        if windows:
            previous = windows[-1]
            finish = max(previous["endMs"], end)
            if (previous["shotStartMs"] == item["shotStartMs"] and start <= previous["endMs"]
                    and finish - previous["startMs"] <= MAX_WINDOW_MS):
                previous["endMs"] = finish
                previous["anchors"].append(item)
                continue
        windows.append({"startMs": start, "endMs": end, "shotStartMs": item["shotStartMs"], "anchors": [item]})
    return windows


def decode_window(source, formats, folder, window, index, timeout, *, max_side=960, max_frames=64,
                  min_step_ms=None, playback_clock=False):
    """Decode native presentation times, optionally spacing selected frames by milliseconds."""
    start, end = window["startMs"], window["endMs"]
    # Include timestamps on either side of a rounding boundary, then trim on the integer clock.
    bounds = (max(0, start - 1), end + 1) if playback_clock else (start, end)
    inputs = scene_source_inputs(source, formats, bounds)
    prefix = f"clip-{index:02d}-"
    filters = []
    if playback_clock:
        # Match the continuous decoder. Rounding after a relative seek can change the visible frame.
        inputs = ["-copyts", "-start_at_zero", *inputs]
        filters.extend(("settb=1/1000", f"trim=start_pts={start}:end_pts={end}"))
    if min_step_ms is not None:
        filters.append(f"select='isnan(prev_selected_t)+gte(t-prev_selected_t,{min_step_ms / 1000:.3f})'")
    filters.extend((f"scale='min({max_side},iw)':'min({max_side},ih)':force_original_aspect_ratio=decrease", "showinfo"))
    command = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "info", "-y", *inputs,
               "-map", "0:V:0", "-an", "-sn", "-filter_threads", "2",
               "-vf", ",".join(filters),
               "-fps_mode", "passthrough", "-start_number", "0", "-frames:v", str(max_frames),
               "-pix_fmt", "rgb24", "-compression_level", "2", "-threads:v", "2",
               str(folder / f"{prefix}%04d.png")]
    result = run_analysis_process(command, check=True, timeout=timeout, capture_output=True, text=True)
    stamps = {}
    clock = MILLISECOND_CLOCK if playback_clock else FRAME_CLOCK
    for frame, value in clock.findall(result.stderr):
        stamp = int(value) if playback_clock else start + round(float(value) * 1000)
        filename = f"{prefix}{int(frame):04d}.png"
        if start <= stamp < end and (folder / filename).is_file():
            stamps.setdefault(stamp, filename)
    return sorted(stamps.items())


def refine_video_tracks(source, formats, duration, report, *, emit):
    """Measure one opt-in layer without modifying observed detector or OCR results."""
    started = perf_counter()
    plan = tracking_plan(report, duration)
    result = {"status": "no-anchors", "anchors": len(plan), "tracks": []}
    if not plan:
        return result
    logger = logging.getLogger(__name__)
    windows = windows_for(plan)
    with queued_stage_slot(VISUAL_SLOT, emit, "track-refinement", already_started=True), temporary_directory() as tmp:
        folder = Path(tmp)
        batches = []
        deadline = perf_counter() + MAX_DECODE_SECONDS
        for index, window in enumerate(windows):
            remaining = deadline - perf_counter()
            if remaining <= 0:
                break
            try:
                frames = decode_window(source, formats, folder, window, index, min(12, remaining))
            except (OSError, ValueError, subprocess.SubprocessError):
                logger.warning("Track refinement decode failed for window at %d ms", window["startMs"])
                continue
            if frames:
                batches.append({"frames": frames, "anchors": window["anchors"]})
        if batches:
            try:
                (folder / "tracking.json").write_text(json.dumps(batches, allow_nan=False), encoding="utf-8")
                result.update(run_worker("voice_studio.vision.track_clarity_worker", [folder], [VISION], timeout=125))
                missing_ocr = result["textVerification"].get("status") == "unavailable"
                result["status"] = "ok" if len(batches) == len(windows) and not missing_ocr else "partial"
            except (OSError, ValueError, subprocess.SubprocessError):
                logger.exception("Track refinement worker failed")
                result["status"] = "unavailable"
        else:
            result["status"] = "unavailable"
        if result["tracks"]:
            from voice_studio.vision.track_speech_refinement import review_early_speech

            result["speechVerification"] = review_early_speech(source, formats, folder, report, result["tracks"])
    result["elapsedMs"] = round((perf_counter() - started) * 1000)
    return result
