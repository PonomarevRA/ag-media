"""Plan review frames from frozen measurements without decoding or modifying the source."""

from collections import Counter
from colorsys import hsv_to_rgb
import json
from math import dist, sqrt

from voice_studio.graph.media_graph_interval import REVIEW_SCORE, coverage_brief, validate_interval
from voice_studio.graph.media_graph_model import box_coordinates
from voice_studio.graph.media_graph_store import stored_motion_evidence
from voice_studio.graph.object_reconciliation import dominant_color, validated_edge_profile, valid_number


SIGNALS = {
    "object_track": ("objects", 5),
    "object_observation": ("objects", 3),
    "object_alias": ("objects", 7),
    "text_observation": ("text", 7),
    "ui_element": ("ui", 3),
    "ui_activity": ("ui", 6),
    "screen_region": ("ui", 4),
    "frame_change": ("motion", 4),
    "camera_motion": ("motion", 2),
    "person_motion": ("motion", 4),
    "person_observation": ("faces", 3),
    "expression_sample": ("faces", 3),
    "utterance": ("speech", 4),
    "overlap": ("speech", 8),
    "dialogue_issue": ("speech", 8),
    "audio_music": ("audio", 5),
    "audio_background": ("audio", 5),
    "audio_intonation": ("audio", 4),
    "shot": ("shots", 5),
}
FOCUS = frozenset(group for group, _ in SIGNALS.values())
FOCUS_BOOST = 12
MAX_COMPARISONS = 1024
MAX_GAP_MS = 1400


def _appearance(previous, data):
    """Compare supported color and undirected texture axes on two adjacent measured crops."""
    earlier = previous["data"]
    first, second = dominant_color(previous), dominant_color({"data": data})
    if first and second:
        yield "dominantRgbDistance", dist(hsv_to_rgb(*first), hsv_to_rgb(*second)) / sqrt(3)
    if earlier.get("box"):
        for match in (data.get("objectMatches") or [])[:3]:
            if (isinstance(match, dict) and match.get("timeMs") == previous["atMs"]
                    and match.get("box") == earlier["box"] and match.get("label") == previous["label"]):
                if valid_number(match.get("edgeSimilarity"), -1, 1):
                    yield "edgeCorrelationDistance", (1 - match["edgeSimilarity"]) / 2
                if valid_number(match.get("chromaGridDistance"), 0, 1):
                    yield "chromaGridDistance", match["chromaGridDistance"]
                break
    before = validated_edge_profile(earlier.get("objectEdgeProfile"))
    after = validated_edge_profile(data.get("objectEdgeProfile"))
    if before and after:
        axes = {axis["cell"]: axis["angleDeg"] for axis in before["axes"]}
        differences = []
        for axis in after["axes"]:
            if axis["cell"] in axes:
                delta = abs(axes[axis["cell"]] - axis["angleDeg"])
                differences.append(min(delta, 180 - delta))
        if len(differences) >= 4:
            yield "textureAxisDeltaDeg", sum(differences) / len(differences)


class _Changes:
    """Bound comparison work and retain one auditable maximum per supported measurement."""

    thresholds = {"dominantRgbDistance": .2, "edgeCorrelationDistance": .5, "chromaGridDistance": .2,
                  "textureAxisDeltaDeg": 30, "personDepthChanged": 1}

    def __init__(self):
        """Unknown metrics have zero pairs, not a measured zero distance."""
        self.previous = {}
        self.metrics = {name: {"pairs": 0, "max": None} for name in self.thresholds}
        self.pairs = 0
        self.truncated = False

    def compare(self, row, data):
        """Use shot-local sample_of tracks and person tracks with a known common shot only."""
        track = row["track"]
        if not track:
            return []
        person = row["kind"] == "person_motion"
        if person:
            if not data.get("faceId") or not data.get("track"):
                return []
            track = track, data["faceId"], data["track"]
        if self.pairs >= MAX_COMPARISONS:
            self.truncated = True
            return []
        previous = self.previous.get(track)
        stamp = row["start_ms"]
        self.previous[track] = {"id": row["id"], "atMs": stamp, "label": row["label"], "data": data}
        if not previous or not 0 < stamp - previous["atMs"] <= MAX_GAP_MS:
            return []
        self.pairs += 1
        if person:
            earlier = previous["data"]
            levels = ("background", "midground", "foreground")
            if (data.get("depth") not in levels or earlier.get("depth") not in levels
                    or data.get("depthBasis") in (None, "unknown") or earlier.get("depthBasis") != data["depthBasis"]):
                return []
            measures = [("personDepthChanged", int(data["depth"] != earlier["depth"]))]
        else:
            measures = _appearance(previous, data)
        reasons = []
        for name, value in measures:
            entry = self.metrics[name]
            entry["pairs"] += 1
            if entry["max"] is None or value > entry["max"]["value"]:
                entry["max"] = {"value": round(value, 5), "fromId": previous["id"], "toId": row["id"],
                                "fromMs": previous["atMs"], "toMs": stamp}
            if value >= self.thresholds[name]:
                reasons.append(name)
        return reasons


def _observations(db, start_ms, end_ms, changes):
    """Stream every relevant node, including late arrivals outside the brief's row cap."""
    placeholders = ",".join("?" for _ in SIGNALS)
    rows = db.execute(
        "SELECT id,kind,start_ms,end_ms,label,data, CASE WHEN kind='utterance' THEN "
        "(SELECT target FROM edge_refs WHERE source=nodes.id AND relation='spoken_by' LIMIT 1) END AS speaker, "
        "CASE WHEN kind IN ('object_observation','person_motion') THEN "
        "(SELECT target FROM edge_refs WHERE source=nodes.id AND relation=CASE nodes.kind "
        "WHEN 'person_motion' THEN 'in_shot' ELSE 'sample_of' END LIMIT 1) END AS track "
        f"FROM nodes WHERE kind IN ({placeholders}) "
        "AND start_ms < ? AND end_ms > ? ORDER BY start_ms,seq", (*SIGNALS, end_ms, start_ms))
    previous_speaker = None
    for row in rows:
        kind = row["kind"]
        group, priority = SIGNALS[kind]
        stamp = row["start_ms"]
        data = json.loads(row["data"])
        box = data.get("box")
        reasons = [kind]
        if kind == "object_track":
            representative = data.get("representative", {})
            stamp = representative.get("timeMs", stamp)
            box = representative.get("box")
            if data.get("sampleCount", 0) >= 2 and row["end_ms"] - row["start_ms"] <= 350:
                reasons.append("brief-track")
                priority = 10
        elif kind == "frame_change":
            recognition = data.get("recognition", {})
            sample = recognition.get("sampleTimeMs")
            if type(sample) is int and stamp <= sample < row["end_ms"]:
                stamp = sample
            if recognition.get("objects"):
                group = "objects"
                reasons.append("crop-object")
                priority = 8
            if recognition.get("text"):
                group = "text"
                reasons.append("crop-text")
                priority = 8
            if recognition.get("evidenceBasis") == "transient-frame":
                reasons.append("transient-frame")
                priority = 11
        elif kind == "utterance":
            speaker = row["speaker"]
            if data.get("overlapUnresolved") or speaker is None:
                reasons.append("speech-review")
                priority = 6
            elif previous_speaker and speaker != previous_speaker:
                reasons.append("speaker-change")
                priority = 7
            previous_speaker = speaker
        elif kind == "object_observation":
            score = data.get("score")
            if type(score) in (float, int) and 0 <= score < REVIEW_SCORE:
                reasons.append("score-review")
                priority = 6
            if data.get("changeTrigger"):
                reasons.append("change-trigger")
                priority = 9
        elif kind == "ui_element" and data.get("basis") == "ocr":
            group, priority = "text", 6
            reasons.append("ui-ocr")
        elif kind == "ui_activity" and not data.get("active"):
            continue
        if type(stamp) is int and start_ms <= stamp < end_ms:
            if row["track"] and (signals := changes.compare(row, data)):
                reasons.extend(signals)
                priority = max(priority, 5)
            yield stamp, group, priority, reasons, row["id"], box_coordinates(box)


def _collect(db, start_ms, end_ms, focus):
    """Merge coincident witnesses and keep one strongest observation per modality."""
    candidates = {}
    counts = Counter()
    cells = Counter()

    def add(stamp, group, priority, reasons, node, box):
        """Boost requested topics, but retain other signals for context."""
        counts[group] += 1
        if box and box[2] and box[3]:
            left, top, width, height = box
            cells[int(8 * (left + width / 2)), int(8 * (top + height / 2))] += 1
        if group in focus:
            priority += FOCUS_BOOST
        groups = candidates.setdefault(stamp, {})
        if group not in groups or priority > groups[group][0]:
            groups[group] = (priority, reasons, node, box)

    changes = _Changes()
    for observation in _observations(db, start_ms, end_ms, changes):
        add(*observation)
    motion = stored_motion_evidence(db) or {}
    for event in motion.get("events", []):
        stamp = event.get("representativeMs")
        if type(stamp) is int and start_ms <= stamp < end_ms:
            confirmed = event.get("evidence") == "confirmed"
            reason = "stabilized-confirmed" if confirmed else "stabilized-candidate"
            add(stamp, "motion", 8 if confirmed else 4, [reason], None, box_coordinates(event.get("box")))
    summary = {"metrics": changes.metrics, "comparedPairs": changes.pairs,
               "pairLimit": MAX_COMPARISONS, "truncated": changes.truncated, "maxGapMs": MAX_GAP_MS,
               "basis": "Adjacent track samples. Zero pairs means unavailable. Depth is ordinal for people only."}
    return candidates, counts, cells, motion.get("status", "unavailable"), summary


def _tiles(cells):
    """Split occupied 4×4 cells with multiple distinct centers into 8×8 children."""
    parents = {}
    for (column, row), count in sorted(cells.items()):
        parents.setdefault((column // 2, row // 2), []).append((column, row, count))
    tiles = []
    for (column, row), children in parents.items():
        if len(children) == 1:
            tiles.append({"box": [column / 4, row / 4, .25, .25], "count": children[0][2]})
        else:
            for child_column, child_row, count in children:
                tiles.append({"box": [child_column / 8, child_row / 8, .125, .125], "count": count})
    return tiles


def _sample(stamp, groups):
    """Report one representative per group without quoting untrusted OCR labels."""
    result = {"atMs": stamp, "reasons": [], "nodeIds": [], "regions": []}
    if not groups:
        result["reasons"].append("coverage")
        return result
    for group, (_, reasons, node, box) in sorted(groups.items(), key=lambda entry: -entry[1][0]):
        result["reasons"].extend(reasons)
        if node:
            result["nodeIds"].append(node)
        if box:
            result["regions"].append({"box": box, "nodeId": node, "group": group, "reasons": reasons})
    return result


def _event_times(candidates, separation, budget):
    """Reserve distinct, sufficiently separated signals before repeating a modality."""
    ranked = []
    for stamp, groups in candidates.items():
        group = next(iter(groups)) if len(groups) == 1 else max(groups, key=lambda key: groups[key][0])
        priority = groups[group][0]
        ranked.append((-priority, -len(groups), stamp, group))
    chosen, seen = [], set()
    repeats = []
    ranked.sort()
    for negative_priority, _, stamp, group in ranked:
        if group in seen and negative_priority > -FOCUS_BOOST:
            repeats.append(stamp)
        elif all(abs(stamp - other) >= separation for other in chosen):
            seen.add(group)
            chosen.append(stamp)
            if len(chosen) == budget:
                return chosen
    if repeats:
        _spread_repeats(chosen, repeats, separation, budget)
    return chosen


def _spread_repeats(chosen, repeats, separation, budget):
    """Append the farthest eligible repeat, preferring the later time on equal gaps."""
    # Each new selection can only shorten an existing nearest distance. Keep one
    # distance per repeat instead of scanning the entire chosen set every round.
    gaps = [min(abs(stamp - other) for other in chosen) for stamp in repeats]
    while len(chosen) < budget:
        best_gap, best_stamp = max(zip(gaps, repeats))
        if best_gap < separation:
            return
        chosen.append(best_stamp)
        if len(chosen) == budget:
            return
        for index, stamp in enumerate(repeats):
            if gaps[index] >= separation:
                gaps[index] = min(gaps[index], abs(stamp - best_stamp))


def _select(candidates, start_ms, end_ms, count):
    """Reserve context slots and suppress nearby repeats before filling the widest gaps."""
    count = min(count, end_ms - start_ms)
    if not candidates:
        return [_sample(start_ms + index * (end_ms - start_ms) // count, {}) for index in range(count)]
    separation = max(1, (end_ms - start_ms) // (3 * count))
    chosen = _event_times(candidates, separation, count - count // 4)
    while len(chosen) < count:
        points = [start_ms - 1, *sorted(chosen), end_ms]
        left, right = max(zip(points, points[1:]), key=lambda pair: pair[1] - pair[0])
        chosen.append((left + right) // 2)
    return [_sample(stamp, candidates.get(stamp)) for stamp in sorted(chosen)]


def attention_map(store, snapshot_id, start_ms, end_ms, frame_count=4, focus=None):
    """Plan 1–32 unique requests within a pinned half-open video interval of at most 60 s.

    Times are source milliseconds, not decoded frame timestamps. Optional focus is a list
    of priority groups. Counts include repeated observations and track representatives.
    Invalid intervals, focus names, media kinds and budgets raise ValueError.
    """
    if type(frame_count) is not int or not 1 <= frame_count <= 32:
        raise ValueError("frame_count must be an integer from 1 to 32.")
    if focus is None:
        focus = []
    if not isinstance(focus, list) or any(not isinstance(item, str) or item not in FOCUS for item in focus):
        raise ValueError("focus must be a list from: " + ", ".join(sorted(FOCUS)))
    topics = sorted(set(focus))
    with store.database(snapshot_id) as db:
        metadata = store.manifest(db)
        validate_interval(metadata, start_ms, end_ms)
        if metadata["kind"] != "video":
            raise ValueError("Attention maps require video.")
        candidates, counts, cells, motion_status, changes = _collect(db, start_ms, end_ms, topics)
    return {
        "schemaVersion": "media-attention/1", "snapshotId": snapshot_id,
        "startMs": start_ms, "endMs": end_ms, "focus": topics, "frameBudget": frame_count,
        "candidateCount": len(candidates), "observations": dict(counts),
        "samples": _select(candidates, start_ms, end_ms, frame_count),
        "tiles": _tiles(cells), "tileBasis": "normalized xywh; counts of observed box centers",
        "coverage": coverage_brief(metadata.get("coverage"), start_ms, end_ms),
        "motionStatus": motion_status, "profileChanges": changes,
        "note": "Review requests only; sparse observations do not verify identity, duration or absence.",
    }
