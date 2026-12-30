"""Small source-pinned views over existing evidence. No model or media decoding."""

import json

from voice_studio.graph.media_graph_store import WINDOW_SQL, describe_source

LAYERS = {"ui": ("scene", "shots", "speech"), "edit": ("shots", "scene", "speech")}
KINDS = {
    "ui": ("screen_region", "ui_element", "text_observation", "ui_activity", "screen_text", "utterance", "shot"),
    "edit": ("shot", "utterance", "text_observation", "pause", "audio_music", "audio_background", "audio_intonation"),
}


def validate_window(meta, start, end):
    """Reject invalid clock ranges before reading the indexed timeline."""
    if meta["kind"] != "video" or type(start) is not int or type(end) is not int:
        raise ValueError("Expected video and integer milliseconds.")
    if not 0 <= start < end <= meta["durationMs"] or end - start > 300000:
        raise ValueError("Expected up to five minutes within source duration.")


def coverage_summary(rows, start, end, *, max_gaps=12):
    """Count the union of covered intervals, retaining explicit gaps and partial results."""
    spans = []
    states = set()
    for row in rows:
        left = max(start, row["startMs"])
        right = min(end, row["endMs"])
        if left >= right:
            continue
        status = row.get("status", "unknown")
        states.add(status)
        if status in ("ok", "sampled", "analyzed", "partial"):
            spans.append((left, right))
    cursor = start
    gaps = []
    for left, right in sorted(spans):
        if left > cursor:
            gaps.append([cursor, left])
        cursor = max(cursor, right)
    if cursor < end:
        gaps.append([cursor, end])
    observed = end - start - sum(b - a for a, b in gaps)
    return {"states": sorted(states) or ["unobserved"], "coveredMs": observed,
            "gaps": gaps[:max_gaps], "omittedGaps": len(gaps) - len(gaps[:max_gaps])}


def snapshot_info(store, snapshot_id, start_ms, end_ms, goal):
    """Return measured coverage and provenance without exposing paths or transcripts."""
    if goal not in LAYERS:
        raise ValueError("Expected ui or edit.")
    with store.database(snapshot_id) as db:
        meta = store.manifest(db)
        validate_window(meta, start_ms, end_ms)
        if meta["snapshotId"] != snapshot_id:
            raise ValueError("Snapshot identity mismatch.")
        counts = {}
        for kind in KINDS[goal]:
            row = db.execute(f"SELECT count(*) FROM nodes WHERE kind=? AND {WINDOW_SQL}",
                             (kind, end_ms, start_ms, start_ms)).fetchone()
            counts[kind] = row[0]
    coverage = {key: coverage_summary(meta["coverage"].get(key, []), start_ms, end_ms)
                for key in LAYERS[goal]}
    return {"snapshotId": snapshot_id, "sourceSha256": meta["source"]["sha256"],
            "sourceStatus": describe_source(meta["source"], [])["status"],
            "durationMs": meta["durationMs"], "startMs": start_ms, "endMs": end_ms,
            "partial": bool(meta.get("provenance", {}).get("progress", {}).get("partial")),
            "goal": goal, "coverage": coverage, "counts": counts,
            "interface": _interface_status(meta["coverage"].get("scene", []), start_ms, end_ms)}


def _rank(info):
    """Prefer relevant observed layers over recency or density of proposed cuts."""
    counts = info["counts"]
    has_ui = 2 if counts.get("ui_element") or counts.get("screen_region") else int(bool(counts.get("text_observation")))
    relevant = has_ui if info["goal"] == "ui" else bool(counts["shot"])
    scores = []
    for layer in info["coverage"].values():
        penalty = 0.5 if "partial" in layer["states"] else 1
        scores.append(layer["coveredMs"] * penalty)
    return (info["sourceStatus"] == "available", relevant, *scores, not info["partial"])


def select_snapshot(store, snapshot_ids, start_ms, end_ms, goal):
    """Rank an explicit short list. Never mix identities or repair missing layers silently."""
    if not 1 <= len(snapshot_ids) <= 12 or len(set(snapshot_ids)) != len(snapshot_ids):
        raise ValueError("Supply 1–12 distinct snapshot IDs.")
    choices = [snapshot_info(store, key, start_ms, end_ms, goal) for key in snapshot_ids]
    if len({(c["sourceSha256"], c["durationMs"]) for c in choices}) != 1:
        raise ValueError("Snapshots must describe the same source and clock.")
    best = max(choices, key=_rank)
    return {"snapshotId": best["snapshotId"], "candidates": choices,
            "basis": "source availability, evidence, layer coverage, completion; ties keep input order"}


def evidence_page(store, snapshot_id, start_ms, end_ms, goal, limit=24, after=0):
    """Read timed references in source order with a bounded continuation and no raw text."""
    info = snapshot_info(store, snapshot_id, start_ms, end_ms, goal)
    if type(limit) is not int or not 1 <= limit <= 60 or type(after) is not int or after < 0:
        raise ValueError("Expected limit 1–60 and nonnegative offset.")
    kinds = KINDS[goal]
    markers = ",".join("?" for _ in kinds)
    with store.database(snapshot_id) as db:
        items = db.execute(f"SELECT id,kind,start_ms,end_ms,data FROM nodes WHERE kind IN ({markers}) "
                           f"AND {WINDOW_SQL} "
                           "ORDER BY start_ms,seq LIMIT ? OFFSET ?",
                           (*kinds, end_ms, start_ms, start_ms, limit + 1, after)).fetchall()
    info["columns"] = ["nodeId", "kind", "startMs", "endMs", "box", "status", "basis"]
    info["events"] = [_reference(row) for row in items[:limit]]
    info["nextAfter"] = after + limit if len(items) > limit else None
    return info


def _interface_status(rows, start, end):
    """Report source-span counters separately from actual in-window observations."""
    result = []
    for row in rows:
        if row['endMs'] <= start or row['startMs'] >= end:
            continue
        engines = {}
        for field in ('statuses', 'interfaceOcrStatuses'):
            for name, status in (row.get(field) or {}).items():
                if name.removeprefix('controls-') in ('apple-vision', 'tesseract', 'pp-ocrv5', 'ocr-fallback', 'ocr'):
                    engines[f'{field}/{name}'] = status
        result.append(dict(spanMs=[row['startMs'], row['endMs']],
                           interfaceStatus=row.get('interfaceStatus', 'unreported'),
                           interfaceFrames=row.get('interfaceFrames'),
                           interfaceOcrCrops=row.get('interfaceOcrCrops'), ocr=engines))
    return {"sourceSpans": result[:12], "omitted": max(0, len(result) - 12)}


def normalized_box(box):
    """Allow only finite, positive, normalized coordinates from imported observations."""
    if not (isinstance(box, list) and len(box) == 4
            and all(type(x) in (int, float) and 0 <= x <= 1 for x in box)
            and box[2] > 0 and box[3] > 0
            and box[0] + box[2] <= 1.0001 and box[1] + box[3] <= 1.0001):
        return None
    return box


def _reference(row):
    """Expose a safe normalized region, plus limits on what the observation proves."""
    data = json.loads(row["data"])
    box = normalized_box(data.get('box'))
    status, reason = 'observed', 'sampled'
    if row['kind'] == 'utterance':
        status, reason = ('uncertain', 'overlap-unresolved') if data.get('overlapUnresolved') else ('observed', 'asr')
    elif row['kind'] == 'shot':
        status, reason = 'candidate', 'boundary-not-verified'
    elif row['kind'] in ('ui_element', 'ui_activity', 'screen_region'):
        status, reason = 'candidate', 'input-not-observed'
    elif row['kind'] in ('text_observation', 'screen_text'):
        status, reason = 'observed', 'ocr-unverified'
    return [row['id'], row['kind'], row['start_ms'], row['end_ms'], box, status, reason]
