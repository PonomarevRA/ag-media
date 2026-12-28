"""Resolve a source observation across immutable snapshots without moving decisions."""

from hashlib import sha256
import json
import re
import sqlite3

from voice_studio.graph.agent_evidence import normalized_box
from voice_studio.graph.media_graph_store import checked_source


SCHEMA = "media-occurrence/1"
SNAPSHOT_SCHEMA = "video-as-code/1"
_COLUMNS = "id,kind,start_ms,end_ms,label,data"
_VOLATILE = {"progress", "eventBus", "sceneStageMs", "sceneReadMs", "sceneSnapshotId", "checkpoints"}
_UI_FIELDS = {"in_screen": "screenId", "in_ui_component": "parentElement",
              "endpoint_a": "from", "endpoint_b": "to"}


def _canonical(value):
    """
    Compare JSON values independently of key order, preserving numeric and boolean types.
    """
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _fingerprint(value):
    """
    Identify canonical JSON without returning labels, transcripts or producer payloads.
    """
    return sha256(_canonical(value).encode()).hexdigest()


def _manifest(store, db, snapshot_id):
    """
    Read the store manifest from db, rejecting a different snapshot_id or stale source.
    """
    meta = store.manifest(db)
    if meta["snapshotId"] != snapshot_id or meta["schemaVersion"] != SNAPSHOT_SCHEMA:
        raise ValueError("Incompatible snapshot.")
    checked_source(meta["source"])
    return meta


def _analysis(meta):
    """
    Retain producer versions and source clock from meta, excluding per-run telemetry.
    """
    provenance = meta.get("provenance", {})
    if not isinstance(provenance, dict) or not isinstance(provenance.get("progress", {}), dict):
        raise ValueError("Invalid snapshot provenance.")
    producer = {k: v for k, v in provenance.items() if k not in _VOLATILE}
    return dict(kind=meta["kind"], durationMs=meta["durationMs"], language=meta["language"],
                frameSize=meta.get("frameSize"), producer=producer)


def _facts(row, relations=()):
    """
    Project an observation row independently of ordinals backed by graph relations.
    """
    data = json.loads(row["data"])
    if not isinstance(data, dict):
        raise ValueError("Invalid observation payload.")
    label = row["label"]
    if row["kind"] == "shot" and re.fullmatch(r"(?:Shot|План) [0-9]+", label):
        label = "shot"
    if row["kind"] in ("ui_element", "ui_connection"):
        for relation, field in _UI_FIELDS.items():
            if relation in relations:
                data.pop(field, None)
    return dict(kind=row["kind"], startMs=row["start_ms"], endMs=row["end_ms"],
                label=label, data=data)


def _observation(db, row, ancestors=()):
    """
    Identify a visit by row content and the measured context of its outgoing links in db.

    A new node number or edge insertion order does not change the context. Sequence
    links are excluded because inserting an unrelated observation changes them.
    Track ancestors on each UI path. A cycle or excessive nesting raises ValueError.
    """
    if row["id"] in ancestors or len(ancestors) >= 64:
        raise ValueError("Unresolved UI hierarchy.")
    context = []
    relations = set()
    for parent in db.execute("""
        SELECT e.relation,n.* FROM edge_refs e JOIN nodes n ON n.id=e.target
        WHERE e.source=? AND e.relation <> 'next'
    """, (row["id"],)):
        relation = parent["relation"]
        relations.add(relation)
        # Parent controls and endpoints can themselves refer to a renumbered screen.
        if parent["kind"] == "ui_element" and relation in _UI_FIELDS:
            evidence = _observation(db, parent, (*ancestors, row["id"]))
        else:
            evidence = _facts(parent)
        context.append([relation, evidence])
    context.sort(key=_canonical)
    return dict(event=_facts(row, relations), context=context)


def _reference(graph_id, meta, row, observation):
    """
    Bind graph_id and measured observation to a row in meta without exposing raw text.
    """
    event = observation["event"]
    key = dict(schemaVersion=SCHEMA, graphId=graph_id, sourceSha256=meta["source"]["sha256"],
               snapshotSchema=meta["schemaVersion"], clock="source_ms", kind=row["kind"],
               startMs=row["start_ms"], endMs=row["end_ms"], box=normalized_box(event["data"].get("box")),
               analysisDigest=_fingerprint(_analysis(meta)), evidenceDigest=_fingerprint(observation))
    # The locator check detects an accidentally mixed pin even for identical duplicates.
    locator = dict(snapshotId=meta["snapshotId"], nodeId=row["id"], occurrenceId=_fingerprint(key))
    return dict(key, **locator, locatorDigest=_fingerprint(locator))


def _read(db, node_id, duration):
    """
    Find a timed node_id in db on the source clock bounded by duration milliseconds.
    """
    if not isinstance(node_id, str) or not node_id:
        raise ValueError("Expected a node ID.")
    row = db.execute(f"SELECT {_COLUMNS} FROM nodes WHERE id=?", (node_id,)).fetchone()
    if row is None or type(row["start_ms"]) is not int or type(row["end_ms"]) is not int:
        raise ValueError("Expected a timed node.")
    if not 0 <= row["start_ms"] <= row["end_ms"] <= duration:
        raise ValueError("Invalid source interval.")
    return row


def occurrence_reference(store, graph_id, snapshot_id, node_id):
    """
    Return a portable reference for node_id in a pinned store snapshot_id.

    graph_id is the caller's authorized workspace/project scope. A reference
    identifies evidence, it does not grant access. ValueError indicates a
    missing or incompatible snapshot, source, scope or timed node.
    """
    if not isinstance(graph_id, str) or not graph_id.strip():
        raise ValueError("Expected a project scope.")
    with store.database(snapshot_id) as db:
        meta = _manifest(store, db, snapshot_id)
        row = _read(db, node_id, meta["durationMs"])
        return _reference(graph_id, meta, row, _observation(db, row))


def _matches(db, observation):
    """
    Compare actual fields in db against observation, stopping at the second match.

    An exact interval excludes split and merged scenes. The digest alone never
    establishes identity and both snapshots must have exactly one candidate.
    """
    event = observation["event"]
    expected = _canonical(observation)
    matches = []
    # Many controls share one frame. Compare local attributes before reading graph edges.
    local = _canonical(event)
    candidates = db.execute(f"""
        SELECT {_COLUMNS} FROM nodes WHERE kind=? AND start_ms=? AND end_ms=?
    """, (event["kind"], event["startMs"], event["endMs"]))
    for row in candidates:
        if row["kind"] != "shot" and row["label"] != event["label"]:
            continue
        if row["kind"] not in ("ui_element", "ui_connection") and _canonical(_facts(row)) != local:
            continue
        if _canonical(_observation(db, row)) == expected:
            matches.append(row)
            if len(matches) == 2:
                break
    return matches


def _review(reason, original=None):
    """
    Report a failed proof with its reason and only a verified original pointer.
    """
    return dict(status="review", reason=reason, original=original, reference=None)


def rebind_occurrence(store, graph_id, snapshot_id, reference):
    """
    Resolve reference in a target store snapshot_id within authorized graph_id.

    Return the explicit original-to-target pair for audit, without rewriting
    either snapshot. Only exact or unique one-to-one rebound results include a
    target reference. Unverified or incompatible input returns review.
    """
    if not isinstance(reference, dict) or reference.get("schemaVersion") != SCHEMA:
        return _review("reference_schema")
    if not isinstance(graph_id, str) or not graph_id.strip() or reference.get("graphId") != graph_id:
        return _review("project_mismatch")
    original = None
    try:
        old_id = reference["snapshotId"]
        with store.database(old_id) as old:
            meta = _manifest(store, old, old_id)
            row = _read(old, reference["nodeId"], meta["durationMs"])
            observation = _observation(old, row)
            verified = _reference(graph_id, meta, row, observation)
            if _canonical(verified) != _canonical(reference):
                return _review("reference_mismatch")
            original = verified
            if old_id == snapshot_id:
                return dict(status="exact", reason="pinned_node", original=original, reference=verified)
            if len(_matches(old, observation)) != 1:
                return _review("ambiguous_original", original)

        with store.database(snapshot_id) as target:
            current = _manifest(store, target, snapshot_id)
            if current["source"]["sha256"] != original["sourceSha256"]:
                return _review("source_mismatch", original)
            if _canonical(_analysis(meta)) != _canonical(_analysis(current)):
                return _review("incompatible_analysis", original)
            if any(m["provenance"].get("progress", {}).get("partial") for m in (meta, current)):
                return _review("partial_snapshot", original)
            matches = _matches(target, observation)
            if not matches:
                return _review("no_match", original)
            if len(matches) > 1:
                return _review("ambiguous_target", original)
            rebound = _reference(graph_id, current, matches[0], observation)
            return dict(status="rebound", reason="one_to_one", original=original, reference=rebound)
    except (ValueError, KeyError, TypeError, sqlite3.Error):
        return _review("unavailable_or_incompatible", original)
