"""Estimate candidate gaze targets from measured directions and same-shot observations."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from math import hypot, isfinite
from voice_studio.vision.track_clarity_plan import normalized_box, shot_starts as report_shot_starts


MEASUREMENT_WINDOW_MS = 350
CONFIRMATION_WINDOW_MS = 600
MIN_DIRECTION_STRENGTH = .21
MIN_CLEARANCE = .08


def finite_tuple(value, size):
    """Validate finite numeric vectors from serialized analysis evidence."""
    if (isinstance(value, (list, tuple)) and len(value) == size
            and all(type(item) in (int, float) and isfinite(item) for item in value)):
        return tuple(value)
    return None


def observed_objects(clips):
    """Index box witnesses rather than carrying an old track box through a plan."""
    rows = []
    for clip in clips:
        label, identity = clip.get("label"), clip.get("id")
        if not isinstance(label, str) or not label or label.casefold() == "person" or not isinstance(identity, str):
            continue
        continued = {item.get("timeMs") for item in clip.get("trackingContinuation") or ()}
        for sample in clip.get("boxSamples") or ():
            if (len(sample) < 2 or type(sample[0]) is not int or sample[0] in continued
                    or not (box := normalized_box(sample[1]))):
                continue
            rows.append((sample[0], box, {"kind": "object", "objectTrackId": identity, "label": label}))
    return sorted(rows, key=lambda row: row[0])


def people_at(timeline, estimated_frames, stamp, shot_start):
    """Use the measured face cell and its source time when it belongs to this shot."""
    step, frames = timeline.get("stepMs"), timeline.get("frames") or ()
    if type(step) is not int or step <= 0 or not 0 <= stamp // step < len(frames):
        return
    index = stamp // step
    witness = index * step
    if witness < shot_start or index in estimated_frames:
        return
    for hit in frames[index]:
        if len(hit) >= 7 and type(hit[6]) is int and (box := normalized_box(hit[1:5])):
            yield witness, box, {"kind": "person", "faceId": hit[6], "track": hit[0]}


def visible_between(timeline, person, start, end):
    """Reject agreement that crosses a disappearance or a face reassignment."""
    step, frames = timeline.get("stepMs"), timeline.get("frames") or ()
    if type(step) is not int or step <= 0 or not 0 <= start // step <= end // step < len(frames):
        return False
    return all(any(len(hit) >= 7 and hit[0] == person["track"] and hit[6] == person["faceId"]
                   for hit in frames[index]) for index in range(start // step, end // step + 1))


def alignment(origin, direction, aspect, box):
    """Score angular agreement with a bounded cone in aspect-correct image coordinates."""
    x, y, width, height = box
    if x <= origin[0] <= x + width and y <= origin[1] <= y + height:
        return None
    dx = (x + width / 2 - origin[0]) * aspect
    dy = y + height / 2 - origin[1]
    distance = hypot(dx, dy)
    forward = dx * direction[0] + dy * direction[1]
    if distance < .035 or forward / distance < .86:
        return None
    perpendicular = abs(dx * direction[1] - dy * direction[0])
    # Cap the allowance so a very large background object cannot win by box size alone.
    allowance = min(.045, (width * aspect * abs(direction[1]) + height * abs(direction[0])) / 2)
    error = max(0., perpendicular - allowance) / distance
    if error > .27:
        return None
    return 1. - error - .08 * min(distance, 1.)


def resolve(person, stamp, aspect, candidates):
    """Return one distinctly aligned, observed candidate or leave the target unknown."""
    gaze = person.get("gaze") or {}
    if gaze.get("basis") != "head-and-irises":
        return None
    confidence = gaze.get("confidence")
    vector = finite_tuple(gaze.get("screenVector"), 2)
    origin = finite_tuple(gaze.get("origin"), 2)
    if (not origin or not all(0 <= coordinate <= 1 for coordinate in origin)
            or not vector or type(confidence) not in (int, float) or not .62 <= confidence <= 1):
        return None
    strength = hypot(*vector)
    if strength < MIN_DIRECTION_STRENGTH:
        return None
    direction = tuple(component / strength for component in vector)
    ranked = {}
    for witness, box, target in candidates:
        if target.get("faceId") == person["faceId"] or target.get("track") == person["track"]:
            continue
        score = alignment(origin, direction, aspect, box)
        if score is None:
            continue
        identity = (target["kind"], target.get("faceId", target.get("objectTrackId")))
        score -= .07 * abs(witness - stamp) / MEASUREMENT_WINDOW_MS
        candidate = (score, {**target, "sampleTimeMs": witness, "box": list(box)})
        if identity not in ranked or score > ranked[identity][0]:
            ranked[identity] = candidate
    order = sorted(ranked.items(), key=lambda item: item[1][0], reverse=True)
    if not order or (len(order) > 1 and order[0][1][0] - order[1][1][0] < MIN_CLEARANCE):
        return None
    identity, (_, target) = order[0]
    return identity, {**target, "basis": "same-shot-gaze-alignment"}


def agrees(prior, identity, target, stamp, timeline, person):
    """Require independent target observations and uninterrupted face continuity."""
    if (not prior or prior[0] != identity or not 0 < stamp - prior[2] <= CONFIRMATION_WINDOW_MS
            or not visible_between(timeline, person, prior[2], stamp)):
        return False
    previous_target = prior[1]
    if target["sampleTimeMs"] == previous_target["sampleTimeMs"]:
        return False
    return target["kind"] == "object" or (
        target["track"] == previous_target["track"] and visible_between(timeline, target, prior[2], stamp))


def attach_gaze_targets(report, shot_starts=()):
    """Annotate a pair of adjacent agreeing measured samples without extending their coverage."""
    evidence = report.get("videoEvidence") or {}
    layer = evidence.get("personLayer") or {}
    frames = layer.get("frames") or ()
    if not frames:
        return False
    cuts = sorted(set(report_shot_starts(report)) | {cut for cut in shot_starts if type(cut) is int and cut >= 0})
    timeline = evidence.get("timeline") or {}
    estimated_frames = set(timeline.get("estimatedFrames") or ())
    objects = observed_objects(report.get("objectTimeline") or ())
    stamps = [row[0] for row in objects]
    pending = {}
    confirmed = defaultdict(dict)
    for row_index, row in enumerate(frames):
        stamp = row.get("timeMs")
        if type(stamp) is not int:
            continue
        shot = bisect_right(cuts, stamp)
        shot_start = cuts[shot - 1] if shot else 0
        left = max(stamp - MEASUREMENT_WINDOW_MS, shot_start)
        right = bisect_right(stamps, stamp + MEASUREMENT_WINDOW_MS)
        if shot < len(cuts):
            right = min(right, bisect_left(stamps, cuts[shot]))
        candidates = [*people_at(timeline, estimated_frames, stamp, shot_start),
                      *objects[bisect_left(stamps, left):right]]
        height, width = row.get("sampleHeight", layer.get("sampleHeight")), row.get("sampleWidth", layer.get("sampleWidth"))
        aspect = width / height if type(width) is int and type(height) is int and height > 0 and width > 0 else 1.
        for index, person in enumerate(row.get("people") or ()):
            if not person.get("gaze") or type(person.get("track")) is not int or type(person.get("faceId")) is not int:
                continue
            key = (shot, person["track"], person["faceId"])
            match = resolve(person, stamp, aspect, candidates)
            prior = pending.pop(key, None)
            if match is None:
                continue
            identity, target = match
            if agrees(prior, identity, target, stamp, timeline, person):
                for row_id, person_id, witness in ((prior[3], prior[4], prior[1]), (row_index, index, target)):
                    confirmed[row_id][person_id] = {**witness, "supportTimesMs": [prior[2], stamp]}
            pending[key] = (identity, target, stamp, row_index, index)
    updated = list(frames)
    changed = False
    for index, row in enumerate(frames):
        annotations = confirmed.get(index, {})
        people = row.get("people") or ()
        if annotations or any("gazeTarget" in person for person in people):
            observations = [{key: value for key, value in person.items() if key != "gazeTarget"}
                            for person in people]
            for person_index, annotation in annotations.items():
                observations[person_index]["gazeTarget"] = annotation
            if observations != people:
                updated[index] = {**row, "people": observations}
                changed = True
    if not changed:
        return False
    report["videoEvidence"] = {**evidence, "personLayer": {**layer, "frames": updated}}
    return True
