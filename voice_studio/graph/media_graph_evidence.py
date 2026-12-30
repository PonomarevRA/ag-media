"""Small, paged answers for detector labels in a single immutable video snapshot."""

import json
from math import isfinite

from voice_studio.graph.media_graph_interval import coverage_brief, validate_interval
from voice_studio.graph.media_graph_store import describe_source, search_phrase

LAYERS = {"ocr": ("text_observation", ("apple-vision", "tesseract", "pp-ocrv5", "ocr-fallback", "ocr")),
          "objects": ("object_observation", ("nanodet", "picodet", "objects"))}


def has_sample(db, window, layer):
    """Only use a detector-wide counter when the query covers its entire declared window."""
    if window.get("samples") == 0:
        return False
    start, end = window["startMs"], window["endMs"]
    if layer == "objects":
        count = window.get("objectFrames")
        if count == 0:
            return False
        if (type(count) is int and count > 0
                and start == window["declaredStartMs"] and end == window["declaredEndMs"]):
            return True
    # Scene samples are not an OCR counter. Look for a timed measurement of this layer,
    # independently of the user's phrase and paging cursor.
    return db.execute("SELECT 1 FROM nodes WHERE kind=? AND start_ms>=? AND start_ms<? LIMIT 1",
                      (LAYERS[layer][0], start, end)).fetchone() is not None


def layer_coverage(db, metadata, layer, start, end):
    """Require explicit detector success throughout the requested range for a sampled negative."""
    scene = metadata.get("coverage", {}).get("scene", [])
    brief = coverage_brief({"scene": scene}, start, end)["modalities"]["scene"]
    engines = LAYERS[layer][1]
    verified = not (brief["unknownMs"] or brief["incompleteWindows"] or brief["omittedWindows"])
    for window in brief["windows"]:
        statuses = window.get("statuses", {})
        if window.get("statusesTruncated") or not any(statuses.get(name) == "ok" for name in engines):
            verified = False
        window["layerSampleConfirmed"] = has_sample(db, window, layer)
        if not window["layerSampleConfirmed"]:
            verified = False
    return {"status": "sampled" if verified else "insufficient", "unknownMs": brief["unknownMs"],
            "incompleteWindows": brief["incompleteWindows"], "omittedWindows": brief["omittedWindows"],
            "windows": brief["windows"], "continuousObservation": False}


def observation(row, snapshot_id, available):
    """Return the original detector box and a pinned frame call without disclosing the local path."""
    data = json.loads(row["data"])
    box = data.get("box")
    if not (isinstance(box, list) and len(box) == 4
            and all(type(x) in (int, float) and isfinite(x) and 0 <= x <= 1 for x in box)
            and box[2] > 0 and box[3] > 0 and box[0] + box[2] <= 1.000001 and box[1] + box[3] <= 1.000001):
        box = None
    result = {"id": row["id"], "timeMs": row["start_ms"], "label": row["label"][:240],
              "truncated": len(row["label"]) > 240, "box": box}
    if available:
        target = {"node_id": row["id"]} if box else {"at_ms": row["start_ms"]}
        result["frame"] = {"tool": "media_graph_frame", "arguments": {"snapshot_id": snapshot_id, **target}}
    return result


def find_evidence(store, snapshot_id, query, start_ms, end_ms, layer="ocr", limit=6, after=0):
    """Search labels inside [start_ms, end_ms), before paging. A miss never proves absence."""
    if layer not in LAYERS or not isinstance(query, str) or len(query) > 300:
        raise ValueError("Expected ocr or objects and a phrase of at most 300 characters")
    if type(limit) is not int or not 1 <= limit <= 12 or type(after) is not int or not 0 <= after < 2**63:
        raise ValueError("Expected a limit of 1–12 and a nonnegative cursor")
    phrase = search_phrase(query)
    with store.database(snapshot_id) as db:
        metadata = store.manifest(db)
        validate_interval(metadata, start_ms, end_ms)
        if metadata["kind"] != "video" or metadata["snapshotId"] != snapshot_id:
            raise ValueError("Expected the specified video snapshot")
        coverage = layer_coverage(db, metadata, layer, start_ms, end_ms)
        rows = db.execute("""
            SELECT n.rowid AS cursor,n.id,n.start_ms,n.label,n.data
            FROM search JOIN nodes n ON n.rowid=search.rowid
            WHERE search MATCH ? AND n.kind=? AND n.start_ms>=? AND n.start_ms<? AND n.rowid>?
            ORDER BY n.rowid LIMIT ?""", ("label : " + phrase, LAYERS[layer][0], start_ms, end_ms,
                                         after, limit + 1)).fetchall()
    source = describe_source(metadata["source"], [])
    matches = [observation(row, snapshot_id, source["status"] == "available") for row in rows[:limit]]
    status = "observed"
    if not matches:
        status = "insufficient_coverage" if coverage["status"] != "sampled" else "not_in_samples"
        if after:
            status = "end_of_page"
    return {"schemaVersion": "media-evidence/1", "snapshotId": snapshot_id,
            "sourceSha256": source["sha256"], "sourceStatus": source["status"], "layer": layer,
            "startMs": start_ms, "endMs": end_ms, "status": status, "coverage": coverage,
            "boxFormat": "normalized-xywh", "matches": matches, "absenceProven": False,
            "nextAfter": rows[limit - 1]["cursor"] if len(rows) > limit else None}
