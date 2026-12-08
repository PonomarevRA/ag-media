"""Select bounded, shot-local anchors from existing detector and OCR observations."""

from bisect import bisect_right
from collections import defaultdict
from math import isfinite

from voice_studio.vision.scene_sampling import evenly_spaced

MAX_BACKTRACK_MS = 360
ANCHORS_PER_KIND = 12
KINDS = ("head", "person", "object", "text")
# Scene OCR is sparse. Group nearby reads for anchor selection only, never for rendering visibility.
DETECTION_GAP_MS = {"head": 120, "person": 550, "object": 600, "text": 1200}


def normalized_box(values):
    """Return a nonempty normalized rectangle from a measured frame."""
    if (not isinstance(values, (list, tuple)) or len(values) != 4
            or any(type(value) not in (int, float) or not isfinite(value) for value in values)):
        return None
    x, y, width, height = values
    if min(x, y) < 0 or max(x, y) >= 1 or min(width, height) <= 0 or max(x + width, y + height) > 1.001:
        return None
    return [x, y, min(width, 1 - x), min(height, 1 - y)]


def overlap(first, second):
    """Measure intersection over union in normalized coordinates."""
    x, y, w, h = first
    a, b, u, v = second
    common = max(0, min(x + w, a + u) - max(x, a)) * max(0, min(y + h, b + v) - max(y, b))
    return common / (w * h + u * v - common)


def shot_starts(report):
    """Respect all already measured scene and face identity cuts."""
    scene = report.get("sceneEvidence") or {}
    video = report.get("videoEvidence") or {}
    editor = video.get("editorTimeline") or {}
    values = [0, *(scene.get("shotStartsMs") or ()), *((video.get("faceTracking") or {}).get("identityCutTimesMs") or ())]
    for rows in (report.get("shotColors"), editor.get("shots")):
        values.extend(row.get("startMs") for row in rows or ())
    return sorted({stamp for stamp in values if type(stamp) is int and stamp >= 0})


def head_observations(report):
    """Yield confirmed head boxes on the face timeline, excluding estimated points."""
    timeline = (report.get("videoEvidence") or {}).get("timeline") or {}
    step = timeline.get("stepMs")
    if type(step) is not int or step <= 0:
        return
    estimated = set(timeline.get("estimatedFrames") or ())
    for index, hits in enumerate(timeline.get("frames") or ()):
        if index in estimated:
            continue
        for hit in hits:
            if len(hit) < 6 or not (box := normalized_box(hit[1:5])):
                continue
            track, face = hit[0], hit[6] if len(hit) > 6 else hit[0]
            yield index * step, f"{track}:{face}", box, str(face), 1.


def person_observations(report):
    """Yield associated, already measured body boxes without promoting gaze-only rows."""
    layer = (report.get("videoEvidence") or {}).get("personLayer") or {}
    for row in layer.get("frames") or ():
        for person in row.get("people") or ():
            face, track = person.get("faceId"), person.get("track")
            if face is not None and track is not None and (box := normalized_box(person.get("box"))):
                yield row["timeMs"], f"{track}:{face}", box, str(face), 1.


def object_observations(report):
    """Use existing local object tracks and ignore previously estimated continuations."""
    for clip in report.get("objectTimeline") or ():
        observed = {row["timeMs"] for row in clip.get("trackingContinuation") or ()}
        if clip.get("label") in {"mobile-ui", "ui"}:
            continue
        for stamp, bounds, score in clip.get("boxSamples") or ():
            if stamp not in observed and type(score) in (int, float) and score >= .5:
                if box := normalized_box(bounds):
                    yield stamp, clip["id"], box, clip.get("label") or "", score


def text_observations(report):
    """Keep accepted OCR lines and use only exact normalized content to link reads."""
    scene = report.get("sceneEvidence") or {}
    for row in scene.get("frames") or ():
        mosaic_boxes = set()
        for region in row.get("interfaces") or ():
            for element in region.get("elements") or ():
                if element.get("basis") == "scroll-mosaic" and (box := normalized_box(element.get("box"))):
                    mosaic_boxes.add(tuple(box))
        for item in row.get("text") or ():
            text = item.get("text")
            if not isinstance(text, str) or sum(char.isalnum() for char in text) < 4:
                continue
            if box := normalized_box(item.get("box")):
                if tuple(box) in mosaic_boxes:
                    continue
                score = item.get("score")
                confidence = score if type(score) in (float, int) and isfinite(score) else .55
                yield row["timeMs"], " ".join(text.casefold().split()), box, text[:160], confidence


OBSERVATIONS = {
    "head": head_observations, "person": person_observations, "object": object_observations, "text": text_observations,
}


def split_runs(observations, cuts, kind):
    """Form nearby runs without joining disjoint copies of the same text."""
    active, closed = defaultdict(list), defaultdict(list)
    gap = DETECTION_GAP_MS[kind]
    for stamp, key, box, label, score in sorted(observations, key=lambda row: row[0]):
        cut = cuts[bisect_right(cuts, stamp) - 1]
        group = key, cut
        candidates, fresh = [], []
        for run in active[group]:
            elapsed = stamp - run[-1][0]
            if elapsed > gap:
                closed[group].append(run)
                continue
            fresh.append(run)
            if elapsed > 0 and (kind != "text" or overlap(box, run[-1][1]) >= .30):
                candidates.append(run)
        if len(candidates) == 1:
            candidates[0].append((stamp, box, label, score))
        else:
            fresh.append([(stamp, box, label, score)])
        active[group] = fresh
    for group, runs in active.items():
        closed[group].extend(runs)
        closed[group].sort(key=lambda run: run[0][0])
    return closed


def candidate_first_observations(observations, cuts, kind):
    """Prefer a close, clearer OCR reading while retaining the first actual observation."""
    for (key, cut), runs in split_runs(observations, cuts, kind).items():
        previous_end = cut - 1
        for run in runs:
            first_ms = run[0][0]
            earliest = max(cut, first_ms - MAX_BACKTRACK_MS, previous_end + 1)
            previous_end = max(previous_end, run[-1][0])
            if first_ms - earliest < 60:
                continue
            if kind in {"head", "person"} and len(run) < 2:
                continue
            if kind == "text":
                close = [item for item in run if item[0] - first_ms <= 150]
                stamp, box, label, score = max(close, key=lambda item: (item[3], item[1][2] * item[1][3]))
            else:
                stamp, box, label, score = run[0]
            yield {"kind": kind, "track": key, "box": box, "label": label, "anchorMs": stamp,
                   "firstObservedMs": first_ms, "earliestMs": earliest, "shotStartMs": cut}


def tracking_plan(report, duration_ms):
    """Bound refinement per kind and supply measured competing regions as vetoes."""
    cuts = shot_starts(report)
    plan = []
    for kind in KINDS:
        observations = list(OBSERVATIONS[kind](report))
        candidates = [row for row in candidate_first_observations(observations, cuts, kind)
                      if row["anchorMs"] < duration_ms]
        candidates.sort(key=lambda row: row["anchorMs"])
        for candidate in evenly_spaced(candidates, ANCHORS_PER_KIND):
            earliest, first_ms = candidate["earliestMs"], candidate["firstObservedMs"]
            competitors = [(stamp, box) for stamp, key, box, _, _ in observations
                           if key != candidate["track"] and earliest <= stamp < first_ms
                           and overlap(box, candidate["box"]) >= .12]
            candidate["competitors"] = evenly_spaced(competitors, 32)
            index = bisect_right(cuts, candidate["anchorMs"])
            candidate["stopMs"] = min(duration_ms, cuts[index] if index < len(cuts) else duration_ms)
            plan.append(candidate)
    return sorted(plan, key=lambda row: row["earliestMs"])
