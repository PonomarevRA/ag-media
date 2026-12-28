"""Append-only decisions in the history database. Only trusted paths can decide."""

from contextlib import closing, contextmanager
from dataclasses import dataclass
import json
import sqlite3
from uuid import uuid4

from voice_studio.graph import editor_pages
from voice_studio.graph.video_history import DATABASE, SCHEMA, _revision, _scope, history_partition
from voice_studio.graph.video_history_events import check_text


@dataclass(frozen=True)
class Draft:
    """A source partition survives reanalysis. Each event pins its own snapshot."""

    key: str
    snapshot: str
    duration: int
    source: tuple
    available: bool
    project: str


def resolve(store, snapshot_id, workspace, project, draft, duration_ms):
    """Resolve the source on the server and distinguish reference and output clocks."""
    for label, value in (("workspace", workspace), ("project", project), ("draft", draft)):
        check_text(value, label, 128)
    if type(duration_ms) is not int or not 0 < duration_ms < 2**53:
        raise ValueError("Invalid output duration")
    scope, _, status = _scope(store, snapshot_id, workspace)
    key = json.dumps([*scope, project, draft], separators=(",", ":"))
    return Draft(key, snapshot_id, duration_ms, scope, status == "available", project)


@contextmanager
def transaction(store, write=False):
    """Lock the legacy and typed revisions together. Read-only calls never create files."""
    path = store.root / DATABASE
    if write:
        path.touch(mode=0o600, exist_ok=True)
    if not path.exists():
        yield None
        return
    mode = "rw" if write else "ro"
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=" + mode, uri=True)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        if write:
            db.execute(SCHEMA)
            db.execute("""CREATE TABLE IF NOT EXISTS editor_events (
                scope TEXT, revision INTEGER, event_id TEXT UNIQUE, snapshot TEXT,
                duration INTEGER, request TEXT, payload TEXT, action TEXT, object_id TEXT,
                field TEXT, value TEXT, target TEXT, original TEXT, legacy_revision INTEGER,
                PRIMARY KEY (scope, revision), UNIQUE (scope, request))""")
            db.execute("""CREATE INDEX IF NOT EXISTS editor_field
                ON editor_events(scope, object_id, field, revision DESC)""")
        yield db


def table(db, name):
    """Support installations with only legacy annotations."""
    return db is not None and db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone() is not None


def revision(db, draft):
    """Return the latest typed revision independent of history page size."""
    if not table(db, "editor_events"):
        return 0
    return db.execute("SELECT coalesce(max(revision),0) FROM editor_events WHERE scope=?",
                      (draft.key,)).fetchone()[0]


def history_revisions(db, draft):
    """
    Read the independent workspace and project counters under one history transaction.
    """
    if not table(db, "events"):
        return 0, 0
    project = history_partition(draft.source, draft.project)
    return _revision(db, draft.source), _revision(db, project)


def legacy_revision(db, draft):
    """
    Preserve the old counter until project notes exist. Each append advances one stream.
    """
    return sum(history_revisions(db, draft))


def review_token(draft, editor, versions):
    """
    Pin a complete history review to the same draft, output clock, editor and both journals.
    """
    return editor_pages.token(["review_legacy", draft.key, draft.snapshot, draft.duration,
                               draft.available, editor, versions])


def plan_revision(db, draft):
    """
    Read the latest passing plan checkpoint in this transaction, or zero before the first.
    """
    if not table(db, "editor_checks"):
        return 0
    return db.execute("SELECT coalesce(max(seq),0) FROM editor_checks WHERE scope=?",
                      (draft.key,)).fetchone()[0]


def validate_change(change, draft, trusted):
    """Accept a closed set of editorial fields. Approval comes from the server."""
    if not isinstance(change, dict):
        raise ValueError("Expected a decision")
    action = change.get("action")
    if not trusted and action != "propose":
        raise ValueError("Local confirmation required")
    required = {"request_id", "expected_revision", "action"}
    if action in ("set", "propose"):
        required.update(("object_id", "field", "value"))
        check_text(change.get("object_id"), "object_id", 128)
        value = change.get("value")
        field = change.get("field")
        if field in ("cut1", "cut2") and change["object_id"] != "film":
            raise ValueError("Cut indices address the film. For a clip use start_ms or end_ms")
        if field in ("cut1", "cut2", "start_ms", "end_ms"):
            if type(value) is not int or not 0 <= value <= draft.duration:
                raise ValueError("Expected output milliseconds")
            if field in ("cut1", "cut2") and value in (0, draft.duration):
                raise ValueError("Cuts must lie inside the output")
        elif field in ("transition", "end", "opening_excludes", "last_word", "text"):
            check_text(value, "value", 600)
        else:
            raise ValueError("Unknown field")
    elif action in ("accept", "reject", "cancel"):
        required.add("target")
        check_text(change.get("target"), "target", 32)
    elif action == "review_legacy":
        required.add("legacy_revision")
        if type(change.get("legacy_revision")) is not int or change["legacy_revision"] <= 0:
            raise ValueError("Missing legacy revision")
    else:
        raise ValueError("Unknown action")
    if set(change) != required:
        raise ValueError("Unexpected decision fields")
    check_text(change["request_id"], "request_id", 128)
    if type(change["expected_revision"]) is not int or change["expected_revision"] < 0:
        raise ValueError("Invalid revision")


def current(db, draft, obj, field):
    """Only a confirmed decision or cancellation changes the active value."""
    return db.execute("""SELECT * FROM editor_events WHERE scope=? AND object_id=? AND field=?
                         AND action IN ('set','accept','cancel') ORDER BY revision DESC LIMIT 1""",
                      (draft.key, obj, field)).fetchone()


def resolve_change(db, draft, change):
    """
    Resolve a pending response, exact active event or history review to the stored fields.
    """
    action = change["action"]
    if action == "review_legacy":
        # The review records counters only. Caller text and role never enter a decision.
        workspace, project = history_revisions(db, draft)
        value = json.dumps({"workspace": workspace, "project": project})
        return None, None, value, None
    obj, field = change.get("object_id"), change.get("field")
    value = json.dumps(change.get("value"), ensure_ascii=False)
    target = change.get("target")
    if target:
        row = db.execute("SELECT * FROM editor_events WHERE scope=? AND snapshot=? AND event_id=?",
                         (draft.key, draft.snapshot, target)).fetchone()
        if not row or row["duration"] != draft.duration:
            raise ValueError("Unknown target in current snapshot")
        obj, field, value = row["object_id"], row["field"], row["value"]
        if action != "cancel":
            consumed = db.execute("SELECT 1 FROM editor_events WHERE scope=? AND target=?",
                                  (draft.key, target)).fetchone()
            if row["action"] != "propose" or consumed:
                raise ValueError("Proposal already resolved or unknown")
    prior = current(db, draft, obj, field)
    original = prior["event_id"] if prior else None
    if action == "cancel" and (not prior or original != target or prior["action"] == "cancel"):
        raise ValueError("Cannot cancel historical decision")
    if action == "accept" and row["original"] != original:
        raise ValueError("Outdated proposal")
    return obj, field, value, original


def _payload(draft, change, origin):
    """Include attribution in the idempotency key without changing existing local payloads."""
    parts = [draft.snapshot, draft.duration, change]
    if origin is not None:
        parts.append(origin)
    return json.dumps(parts, sort_keys=True)


def _receipt(db, draft, change, payload, *, require_active):
    """Replay an exact request. A withdrawn confirmation must not appear active again."""
    row = db.execute("SELECT * FROM editor_events WHERE scope=? AND request=?",
                     (draft.key, change["request_id"])).fetchone()
    if not row:
        return None
    if row["payload"] != payload:
        raise ValueError("request_id conflict")
    if change["action"] == "review_legacy" and change["legacy_revision"] != legacy_revision(db, draft):
        raise ValueError("legacy_revision_conflict")
    if require_active:
        active = current(db, draft, row["object_id"], row["field"])
        if not active or active["event_id"] != row["event_id"]:
            raise ValueError("confirmation_superseded")
    return {"revision": row["revision"], "event_id": row["event_id"], "replayed": True}


def _preview(resolved, legacy):
    """Describe the exact target value, previous decision and concurrent history version."""
    obj, field, value, original = resolved
    return {"object_id": obj, "field": field, "value": json.loads(value),
            "original": original, "legacy_revision": legacy}


def confirmation_preview(store, draft, change, origin):
    """
    Preview a pending proposal response or a history review before opening a form.

    A rejected proposal stays consumed. Replaying an approval requires an active decision.
    """
    validate_change(change, draft, trusted=True)
    review = change["action"] == "review_legacy"
    if change["action"] not in ("accept", "reject", "review_legacy") or not draft.available:
        raise ValueError("Expected a confirmation on an available source")
    with transaction(store) as db:
        if table(db, "editor_events"):
            prior = _receipt(db, draft, change, _payload(draft, change, origin),
                             require_active=change["action"] == "accept")
            if prior:
                return prior
        elif not review:
            raise ValueError("Unknown proposal")
        editor = revision(db, draft)
        if change["expected_revision"] != editor:
            raise ValueError("revision_conflict")
        versions = history_revisions(db, draft)
        if review:
            if change["legacy_revision"] != sum(versions):
                raise ValueError("legacy_revision_conflict")
            if origin.get("review_token") != review_token(draft, editor, versions):
                raise ValueError("Read all pages of media_decision_history for this draft")
        return _preview(resolve_change(db, draft, change), sum(versions))


def append(store, draft, change, *, trusted=False, confirmation=None):
    """
    Commit one scoped request after rechecking the confirmed preview under the writer lock.

    Only trusted server code may mark a form as confirmed. A rejected proposal leaves
    the active value unchanged and cannot later be accepted.
    """
    validate_change(change, draft, trusted)
    if not draft.available:
        raise ValueError("Unavailable source")
    if confirmation is not None and (not trusted or change["action"] not in ("accept", "reject", "review_legacy")):
        raise ValueError("Unexpected confirmation")
    origin = confirmation["origin"] if confirmation is not None else None
    payload = _payload(draft, change, origin)
    with transaction(store, write=True) as db:
        prior = _receipt(db, draft, change, payload,
                         require_active=confirmation is not None and change["action"] == "accept")
        if prior:
            return prior
        version = revision(db, draft)
        if change["expected_revision"] != version:
            raise ValueError("revision_conflict")
        legacy = legacy_revision(db, draft)
        if change.get("legacy_revision", legacy) != legacy:
            raise ValueError("legacy_revision_conflict")
        resolved = resolve_change(db, draft, change)
        if confirmation is not None and confirmation["preview"] != _preview(resolved, legacy):
            raise ValueError("confirmation_changed")
        obj, field, value, original = resolved
        event_id = uuid4().hex
        db.execute("""INSERT INTO editor_events VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                   (draft.key, version + 1, event_id, draft.snapshot, draft.duration,
                    change["request_id"], payload, change["action"], obj, field, value,
                    change.get("target"), original, legacy))
        return {"revision": version + 1, "event_id": event_id, "replayed": False}
