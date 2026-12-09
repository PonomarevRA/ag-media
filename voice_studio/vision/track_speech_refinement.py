"""Verify speech on opt-in recovered head samples using the original local audio."""

from bisect import bisect_right
import json
import subprocess

from voice_studio.core.analysis_cancel import analysis_check_output
from voice_studio.core.optional_runtime import runtime_environment, runtime_ready
from voice_studio.core.worker_process import worker_command
from voice_studio.mod_runtime import is_replacement, worker_environment
from voice_studio.synthesis.engines import ffmpeg
from voice_studio.vision.scene_sampling import evenly_spaced
from voice_studio.vision.track_clarity_plan import normalized_box, shot_starts
from voice_studio.vision.video_activity_chunks import STEP
from voice_studio.vision.video_revolver import ASD_WEIGHTS, LEGACY_PYTHON, PYTHON

MAX_CHECKS = 4
MIN_EARLY_FRAMES = 3
MIN_CONTEXT_FRAMES = 8
MAX_CONTEXT_FRAMES = 20


def head_identity(row):
    """Read the source track and face from the head refinement key."""
    parts = str(row.get("track", "")).split(":")
    if row.get("kind") != "head" or len(parts) != 2 or not all(part.isdecimal() for part in parts):
        return None
    track, face = map(int, parts)
    return (track, face) if track > 0 and face > 0 else None


def measured_context(frames, estimated, first, limit, track, face):
    """Require unique positive activity and contiguous original detections at the join."""
    boxes, positive = [], 0
    for index in range(first, min(limit, len(frames), first + MAX_CONTEXT_FRAMES)):
        if index in estimated:
            break
        box, active = None, False
        for hit in frames[index]:
            if len(hit) < 7:
                continue
            if (hit[0], hit[6]) == (track, face):
                if box is not None:
                    return []
                box, active = normalized_box(hit[1:5]), hit[5] == 1
            elif hit[5] == 1:
                return []
        if box is None or (not boxes and not active):
            break
        positive += active
        boxes.append(box)
    # The last crop can be lost to the MFCC analysis window at EOF.
    return boxes if len(boxes) > MIN_CONTEXT_FRAMES and positive * 4 >= len(boxes) * 3 else []


def early_boxes(samples, frames, first, limit, track, face):
    """Use only a contiguous early suffix with timed optical-flow support."""
    boxes = []
    index = len(samples) - 1
    for frame in range(first - 1, limit - 1, -1):
        stamp = frame * STEP
        while index >= 0 and samples[index]["timeMs"] > stamp:
            index -= 1
        if index < 0 or stamp >= samples[index]["endMs"]:
            break
        if frame >= len(frames) or any(len(hit) >= 7 and hit[5] == 1 and (hit[0], hit[6]) != (track, face)
                                     for hit in frames[frame]):
            break
        box = normalized_box(samples[index].get("box"))
        if box is None:
            break
        boxes.append(box)
    return list(reversed(boxes))


def speech_checks(report, tracks):
    """Plan bounded checks within one known cue, one shot and one track."""
    video = report.get("videoEvidence") or {}
    timeline = video.get("timeline") or {}
    if timeline.get("stepMs") != STEP or not (frames := timeline.get("frames")):
        return []
    cuts = shot_starts(report)
    estimated = set(timeline.get("estimatedFrames") or ())
    cues = report.get("segments") or ()
    plans = []
    for head in tracks:
        if ((identity := head_identity(head)) is None or head.get("basis") != "optical-flow-verified"
                or len(set(head.get("measuredSupportMs") or ())) < 2):
            continue
        track, face = identity
        join = head["firstObservedMs"]
        lower = head["visibleFromMs"]
        if join % STEP or join - lower < MIN_EARLY_FRAMES * STEP:
            continue
        upcoming = bisect_right(cuts, join)
        shot_end = cuts[upcoming] if upcoming < len(cuts) else len(frames) * STEP
        candidates = [cue for cue in cues if cue["startMs"] <= join - MIN_EARLY_FRAMES * STEP < join < cue["endMs"]]
        if len(candidates) != 1:
            continue
        cue = candidates[0]
        if cue.get("overlap") or cue.get("overlaps") or cue.get("visualFace") not in (None, face):
            continue
        left = max(lower, cue["startMs"], cuts[upcoming - 1])
        right = min(cue["endMs"], shot_end)
        first = join // STEP
        earlier = early_boxes(head["samples"], frames, first, (left + STEP - 1) // STEP, track, face)
        if len(earlier) < MIN_EARLY_FRAMES:
            continue
        start = (first - len(earlier)) * STEP
        context = measured_context(frames, estimated, first, right // STEP, track, face)
        if not context:
            continue
        end = join + len(context) * STEP
        if any(other is not cue and other["startMs"] < end and other["endMs"] > start for other in cues):
            continue
        plans.append({"track": track, "faceId": face, "cueStartMs": cue["startMs"], "startMs": start,
                      "joinMs": join, "endMs": end, "boxes": [*earlier, *context]})
    return evenly_spaced(sorted(plans, key=lambda row: row["startMs"]), MAX_CHECKS)


def decode_speech_check(source, formats, folder, index, row):
    """Decode a short 25 fps proxy and aligned mono 16 kHz audio from the source."""
    video, audio = folder / f"speech-{index}.mp4", folder / f"speech-{index}.wav"
    duration = str((row["endMs"] - row["startMs"]) / 1000)
    ffmpeg(["-protocol_whitelist", "file,pipe", "-format_whitelist", formats,
            "-ss", str(row["startMs"] / 1000), "-i", str(source), "-t", duration,
            "-map", "0:V:0", "-vf", "fps=25:start_time=0,scale=640:640:force_original_aspect_ratio=decrease:force_divisible_by=2",
            "-c:v", "libx264", "-preset", "ultrafast", str(video),
            "-map", "0:a:0", "-af", "aresample=16000:first_pts=0,apad", "-ac", "1", "-c:a", "pcm_s16le",
            "-t", duration, str(audio)], timeout=12)
    return {**row, "video": video.name, "audio": audio.name}


def review_early_speech(source, formats, folder, report, tracks):
    """Score the new frames independently and attach only local speech evidence."""
    checks = speech_checks(report, tracks)
    result = {"status": "no-anchors", "attempted": len(checks), "scored": 0, "confirmed": 0}
    if not checks:
        return result
    if (is_replacement("vision.active-speaker", "builtin.light-asd") or not ASD_WEIGHTS.is_file()
            or not (LEGACY_PYTHON.is_file() or runtime_ready("light-asd"))):
        return {**result, "status": "unavailable"}
    inputs = []
    for index, row in enumerate(checks):
        try:
            inputs.append(decode_speech_check(source, formats, folder, index, row))
        except (OSError, ValueError, subprocess.SubprocessError):
            continue
    if not inputs:
        return {**result, "status": "unavailable"}
    request = folder / "track-speech.json"
    try:
        request.write_text(json.dumps({"weights": str(ASD_WEIGHTS), "checks": inputs}), encoding="utf-8")
        environment = runtime_environment("light-asd", worker_environment(), extra_groups=("vision",))
        output = analysis_check_output(worker_command(PYTHON, "voice_studio.workers.track_speech_worker", request),
                                       env=environment, stderr=subprocess.DEVNULL, timeout=30)
        scored = json.loads(output)["checks"]
    except (OSError, ValueError, KeyError, subprocess.SubprocessError):
        return {**result, "status": "unavailable"}
    by_head = {(head["track"], head["firstObservedMs"]): head for head in tracks if head["kind"] == "head"}
    for row in scored:
        if witness := row.get("speech"):
            by_head[f"{row['track']}:{row['faceId']}", row["joinMs"]]["earlySpeech"] = witness
            result["confirmed"] += 1
    return {**result, "status": "ok" if len(scored) == len(checks) else "partial", "scored": len(scored)}
