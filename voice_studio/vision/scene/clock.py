"""Parse the native frame clock and merge measured shot boundaries."""

from bisect import bisect_left
import re

SCENE_CUT_THRESHOLD = 0.30
LOW_CONTRAST_CUT = 0.16
CLOCK_FILTER = ("scale=112:112:force_original_aspect_ratio=decrease,"
                "select='gte(scene,0)',metadata=mode=print:key=lavfi.scene_score:file=frames.log")
SCENE_FRAME = re.compile(r"^frame:(\d+)\s+pts:\S+\s+pts_time:(\S+)")


def read_frame_clock(folder, *, include_scores=False):
    """Read the same low-resolution cut scores for either scan path."""
    frames, scores = [], []
    with (folder / "frames.log").open() as lines:
        for line in lines:
            match = SCENE_FRAME.match(line)
            if match:
                frame, pts = match.groups()
                frames.append((int(frame), round(float(pts) * 1000)))
                scores.append(0)
            elif frames and line.startswith("lavfi.scene_score="):
                scores[-1] = float(line.partition("=")[2])
    cuts = scene_cuts(scores)
    if include_scores:
        return frames, cuts, scores
    return frames, cuts


def scene_cuts(scores):
    """Recover isolated hard transitions whose low contrast hides them from the main threshold."""
    cuts = []
    for index, score in enumerate(scores):
        if score > SCENE_CUT_THRESHOLD:
            cuts.append(index)
        elif index and score >= LOW_CONTRAST_CUT:
            surrounding = scores[max(0, index - 3):index] + scores[index + 1:index + 4]
            if surrounding and score > 3 * max(surrounding):
                cuts.append(index)
    return cuts


def merge_shot_cuts(frames, native_cuts, supplied_cuts):
    """Keep native cuts precise and use the shared visual timeline to recover additional cuts."""
    stamps = [stamp for _, stamp in frames]
    native_stamps = sorted(stamps[index] for index in native_cuts)
    cuts = set(native_cuts)
    for row in supplied_cuts:
        stamp = row["startMs"]
        closest = bisect_left(native_stamps, stamp - 80)
        if closest < len(native_stamps) and native_stamps[closest] <= stamp + 80:
            continue
        cuts.add(bisect_left(stamps, stamp))
    return cuts
