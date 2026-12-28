"""Bind a technical edit check to the current editorial and plan revisions."""

from hashlib import sha256
import json

from voice_studio.graph import editor_ledger as ledger
from voice_studio.graph.agent_plan import validate_plan
from voice_studio.graph.editor_context import projection
from voice_studio.graph.editor_match import compare


def _materialize(plan, story, ids, issues):
    """Read cut times from the submitted clips, never from a separate model claim."""
    ordered = sorted((c for c in plan["clips"] if c["track"] == "video"), key=lambda c: c["start_ms"])
    film = dict(story)
    for i, name in enumerate(("cut1", "cut2"), 1):
        value = ordered[i]["start_ms"] if len(ordered) > i else None
        if name in story and (type(story[name]) is not int or story[name] != value):
            issues.append("story_timing_mismatch:" + name)
        film[name] = value
    film.update(start_ms=0, end_ms=plan["duration_ms"])
    # Captions and style belong to a stable clip ID. Only the edit list supplies timing.
    annotations = story.get("objects", {})
    if not isinstance(annotations, dict):
        raise ValueError("Expected annotations by clip ID")
    objects = {}
    if ids is not None:
        if not isinstance(ids, list) or len(ids) != len(plan["clips"]):
            issues.append("invalid_clip_ids")
            return film, {}
        for key, clip in zip(ids, plan["clips"]):
            if type(key) is not str or not key.strip() or len(key) > 128 or key in objects or key == "film":
                issues.append("invalid_clip_ids")
                return film, {}
            fields = annotations.get(key, {})
            if not isinstance(fields, dict) or set(fields) - {"text", "transition", "end", "scenes"}:
                raise ValueError("Invalid clip annotation")
            objects[key] = {**fields, "start_ms": clip["start_ms"], "end_ms": clip["end_ms"]}
    if annotations.keys() - objects.keys():
        issues.append("unbound_clip_annotation")
    return film, objects


def _checkpoint(db, draft, state, plan, metadata):
    """
    Save the passing plan digest and its validated clip IDs in one history transaction.

    The identifiers belong to this draft snapshot and duration. An older checkpoint
    or a check without IDs cannot prove that a named clip belongs to the plan.
    """
    digest = sha256(json.dumps([plan, metadata], sort_keys=True, allow_nan=False).encode()).hexdigest()
    db.execute("""CREATE TABLE IF NOT EXISTS editor_checks(
        scope TEXT, seq INTEGER, version TEXT, digest TEXT, PRIMARY KEY(scope,seq))""")
    # Keep the original table writable by versions that store only the digest.
    db.execute("""CREATE TABLE IF NOT EXISTS editor_check_clips(
        scope TEXT, seq INTEGER, snapshot TEXT, duration INTEGER, clip_ids TEXT,
        PRIMARY KEY(scope,seq))""")
    number = state["plan_revision"] + 1
    db.execute("INSERT INTO editor_checks VALUES(?,?,?,?)", (draft.key, number, state["version"], digest))
    db.execute("INSERT INTO editor_check_clips VALUES(?,?,?,?,?)",
               (draft.key, number, draft.snapshot, draft.duration, json.dumps(metadata.get("clip_ids") or [])))
    return {"plan_revision": number, "digest": digest}


def validate_edit(store, snapshot_id, plan, editorial):
    """Check complete state under the writer lock when committing. Never trust a caller's subset."""
    allowed = {"scope", "version", "story", "clip_ids", "checkpoint"}
    if not isinstance(editorial, dict) or set(editorial) - allowed:
        raise ValueError("Invalid editorial envelope")
    scope = editorial.get("scope")
    story = editorial.get("story", {})
    checkpoint = editorial.get("checkpoint", False)
    if not isinstance(scope, dict) or scope.get("snapshot_id") != snapshot_id:
        raise ValueError("Expected the same pinned snapshot")
    if not isinstance(story, dict) or type(checkpoint) is not bool:
        raise ValueError("Expected a story object and boolean checkpoint")
    result = validate_plan(store, snapshot_id, plan)
    with ledger.transaction(store, write=checkpoint) as db:
        draft = ledger.resolve(store, **scope)
        state = projection(db, draft)
        issues = list(state["problems"])
        if state["version"] != editorial.get("version"):
            issues.append("stale_version")
        if not state["decisions"]:
            issues.append("no_confirmed_decisions")
        errors = []
        if result["valid"]:
            if result["duration_ms"] != draft.duration:
                issues.append("duration_mismatch")
            film, objects = _materialize(plan, story, editorial.get("clip_ids"), issues)
            errors = compare(state["decisions"], film, objects)
        else:
            issues.append("technical_failure")
        result["technical_ready"] = result["ready"]
        result["editorial"] = dict(matches=not issues and not errors, problems=issues,
                                   mismatches=errors[:64], omitted=max(0, len(errors)-64),
                                   semantic_review="not_evaluated")
        result["ready"] = result["technical_ready"] and result["editorial"]["matches"]
        if checkpoint and result["ready"]:
            result["checkpoint"] = _checkpoint(db, draft, state, plan, editorial)
    return result
