"""Select consecutive source frames and verify two-frame object detections."""

from voice_studio.vision.frame_change_events import direct_crop_witnesses
from voice_studio.vision.scene_sampling import evenly_spaced


MAX_PAIRS = 32
MAX_PAIR_MS = 150
PAIR_TRIGGER = "two-frame-nanodet"


def transient_pairs(frames, frame_indices, cuts, report, side):
    """Yield the two visible frames and a measured region for each eligible event."""
    by_event = {}
    for event in report.get("events", ()):
        if event["eventBasis"] != "roi-pixel-return":
            continue
        start = frame_indices.get(event["onsetFrame"])
        if start is None or start + 2 >= len(frames):
            continue
        first, second, returned = frames[start:start + 3]
        if (first[1] == event["eventStartMs"] < second[1] < returned[1] == event["eventEndMs"]
                and returned[1] - first[1] <= MAX_PAIR_MS
                and not any(index in cuts for index in range(start, start + 3))):
            by_event[event["eventId"]] = (first, second)

    rows = []
    for row in report.get("rows", ()):
        witnesses = [witness for witness in row.get("eventWitnesses", ()) if witness["eventId"] in by_event]
        if witnesses:
            rows.append({**row, "eventWitnesses": witnesses})
    chosen = evenly_spaced(direct_crop_witnesses(rows, side), MAX_PAIRS)
    for row, index, witness in chosen:
        yield by_event[witness["eventId"]], {"eventId": witness["eventId"], "box": row["regions"][index]["box"]}


def confirm_pair(detections, region):
    """Keep the best same-label pair supported by both the pixels and the two detections."""
    from voice_studio.vision.scene_objects import iou

    maximum_area = region[2] * region[3] * 1.8
    candidates = []
    for frame in detections:
        local = []
        for item in frame:
            box = item["box"]
            if item["score"] >= .46 and box[2] * box[3] <= maximum_area:
                support = iou(box, region)
                if support >= .30:
                    local.append((item, support))
        candidates.append(local)
    best = None
    for left, left_support in candidates[0]:
        for right, right_support in candidates[1]:
            if left["label"] != right["label"]:
                continue
            overlap = iou(left["box"], right["box"])
            if overlap < .50 or max(left["score"], right["score"]) < .50:
                continue
            rank = (min(left_support, right_support), overlap, min(left["score"], right["score"]))
            if best is None or rank > best[0]:
                best = rank, (left, right)
    return None if best is None else best[1]
