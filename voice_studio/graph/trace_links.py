"""Versioned directed evidence links in the same transaction domain as editorial decisions."""

from functools import partial
from hashlib import sha256
import json

from voice_studio.graph import editor_ledger as ledger, trace_rebuild
from voice_studio.graph.agent_occurrence import rebind_occurrence
from voice_studio.graph.media_graph_store import checked_source
from voice_studio.graph.video_history_events import check_text


_CONFLICT = ("Trace revision conflict. Read media_trace_links(scope), reconcile changes and "
             "send all four expected_* revisions.")


# Each edge points from a dependent to its basis. Impact follows the same rows in reverse.
RELATIONS = {
    "implements": ({"clip"}, "decision"),
    "accepts": ({"decision"}, "proposal"),
    "motivated_by": ({"decision", "clip", "proposal"}, "claim"),
    "derived_from": ({"claim"}, "claim"),
    "supported_by": ({"claim"}, "observation"),
    "contradicted_by": ({"claim"}, "observation"),
    "co_occurs": ({"claim"}, "observation"),
    "text_match": ({"claim"}, "observation"),
    "references": ({"clip", "decision"}, "observation"),
}


def snapshot_meta(store, draft):
    """
    Recheck the current source bytes when a previously resolved draft is reused.
    """
    with store.database(draft.snapshot) as source:
        meta = store.manifest(source)
    if not draft.available or meta["snapshotId"] != draft.snapshot or meta["source"]["sha256"] != draft.source[1]:
        raise ValueError("Unavailable or inconsistent source")
    checked_source(meta["source"])
    return meta


def _schema(db):
    """
    Install append-only link roots and both adjacency indexes inside the existing write.
    """
    db.execute("""CREATE TABLE IF NOT EXISTS trace_versions (
        root INTEGER PRIMARY KEY, scope TEXT, snapshot TEXT, duration INTEGER, revision INTEGER,
        editor INTEGER, legacy INTEGER, plan INTEGER, clips_checked INTEGER,
        UNIQUE(scope,snapshot,duration,revision))""")
    # Old clients can still write roots without evidence of clip membership.
    columns = {column[1] for column in db.execute("PRAGMA table_info(trace_versions)")}
    if "plan" not in columns:
        db.execute("ALTER TABLE trace_versions ADD COLUMN plan INTEGER")
    if "clips_checked" not in columns:
        db.execute("ALTER TABLE trace_versions ADD COLUMN clips_checked INTEGER")
    db.execute("""CREATE TABLE IF NOT EXISTS trace_links (
        root INTEGER, seq INTEGER, source TEXT, target TEXT, payload TEXT, PRIMARY KEY(root,seq))""")
    db.execute("CREATE INDEX IF NOT EXISTS trace_out ON trace_links(root,source,seq)")
    db.execute("CREATE INDEX IF NOT EXISTS trace_in ON trace_links(root,target,seq)")
    db.execute("""CREATE TABLE IF NOT EXISTS trace_nodes (
        root INTEGER, node TEXT, outgoing INTEGER, incoming INTEGER, PRIMARY KEY(root,node))""")
    db.execute("""CREATE TABLE IF NOT EXISTS trace_builds (
        root INTEGER PRIMARY KEY, inputs TEXT NOT NULL, digest TEXT NOT NULL)""")


def version(db, draft, number=None):
    """
    Resolve number or the latest root for the exact draft, returning None before publication.
    """
    if not ledger.table(db, "trace_versions"):
        return None
    partition = draft.key, draft.snapshot, draft.duration
    sql = "SELECT * FROM trace_versions WHERE scope=? AND snapshot=? AND duration=?"
    if number is not None:
        return db.execute(sql + " AND revision=?", (*partition, number)).fetchone()
    return db.execute(sql + " ORDER BY revision DESC LIMIT 1", partition).fetchone()


def revision(db, draft):
    """
    Read the current link revision for draft in db, or zero when unpublished.
    """
    row = version(db, draft)
    return row["revision"] if row else 0


def links_at(db, draft, revision):
    """
    Yield typed links in insertion order including parallel edges at a published revision.

    The caller owns the transaction. An unknown revision raises ValueError, unlike
    an explicitly published empty set which yields no rows.
    """
    if type(revision) is not int or not 0 < revision < 2**63:
        raise ValueError("Invalid link revision")
    root = version(db, draft, revision)
    if root is None:
        raise ValueError("Unknown link revision")
    for row in db.execute("SELECT payload FROM trace_links WHERE root=? ORDER BY seq", (root["root"],)):
        yield json.loads(row["payload"])


def input_revisions(db, draft):
    """
    Read the editor, legacy history and plan revisions under the caller's transaction.
    """
    return ledger.revision(db, draft), ledger.legacy_revision(db, draft), ledger.plan_revision(db, draft)


def _clip_ids(db, draft, plan):
    """
    Resolve clip IDs for this exact draft and checkpoint, in plan order.

    None means no plan. An empty list permits no clips, including when the checkpoint
    predates stored IDs or belongs to another snapshot or output duration.
    """
    if plan == 0:
        return None
    if not ledger.table(db, "editor_check_clips"):
        return []
    row = db.execute("""SELECT clip_ids FROM editor_check_clips
                        WHERE scope=? AND seq=? AND snapshot=? AND duration=?""",
                     (draft.key, plan, draft.snapshot, draft.duration)).fetchone()
    return json.loads(row["clip_ids"]) if row else []


def current_links(store, draft):
    """
    Read the full last publication and live expected revisions in one history transaction.

    The returned links preserve order and exclude derived status for safe editing.
    Stale rows are available for reconciliation even when traversal is blocked.
    """
    snapshot_meta(store, draft)
    with ledger.transaction(store) as db:
        row = version(db, draft)
        revisions = input_revisions(db, draft)
        editor, legacy, plan = revisions
        number = row["revision"] if row else 0
        links = []
        if row:
            for item in links_at(db, draft, number):
                item.pop("status", None)
                links.append(item)
        return dict(links=links, expected_revision=number, expected_editor_revision=editor,
                    expected_legacy_revision=legacy, expected_plan_revision=plan,
                    clip_ids=_clip_ids(db, draft, plan),
                    stale=row is not None and not trace_rebuild.is_current(row, revisions))


def production_claim_id(clip_id, group=None):
    """Name one technique per clip unless the author explicitly supplies a shared group."""
    kind, value = ("clip", clip_id) if group is None else ("group", group)
    check_text(value, kind, 128)
    return f"technique-{kind}-" + sha256(value.encode("utf-8")).hexdigest()


def key(endpoint):
    """
    Qualify a validated endpoint by kind within an already pinned graph root.
    """
    kind = endpoint["kind"]
    identifier = endpoint["reference"]["nodeId"] if kind == "observation" else endpoint["id"]
    return kind + ":" + identifier


def endpoint_event(store, db, draft, endpoint):
    """
    Check the endpoint in the exact draft and return its ledger event when applicable.

    Snapshot migration is always an explicit rebind operation. Only live decisions
    may be cited as current. Publication checks clip membership against the plan.
    """
    if not isinstance(endpoint, dict):
        raise ValueError("Invalid endpoint")
    kind = endpoint.get("kind")
    if kind == "observation" and set(endpoint) == {"kind", "reference"}:
        ref = endpoint["reference"]
        if not isinstance(ref, dict) or ref.get("snapshotId") != draft.snapshot:
            raise ValueError("Expected pinned observation")
        if rebind_occurrence(store, draft.key, draft.snapshot, ref)["status"] != "exact":
            raise ValueError("Invalid observation")
        return None
    if set(endpoint) != {"kind", "id"} or kind not in ("clip", "claim", "proposal", "decision"):
        raise ValueError("Invalid endpoint fields")
    check_text(endpoint["id"], "id", 128)
    if kind in ("clip", "claim"):
        return None
    if not ledger.table(db, "editor_events"):
        raise ValueError("Unknown editor event")
    row = db.execute("""SELECT * FROM editor_events
        WHERE scope=? AND snapshot=? AND duration=? AND event_id=?""",
        (draft.key, draft.snapshot, draft.duration, endpoint["id"])).fetchone()
    actions = ("propose",) if kind == "proposal" else ("set", "accept")
    if not row or row["action"] not in actions:
        raise ValueError("Wrong editor event or version")
    if kind == "decision":
        current = ledger.current(db, draft, row["object_id"], row["field"])
        if current["event_id"] != row["event_id"]:
            raise ValueError("Historical decision")
    return row


def _validated(store, db, draft, link, *, clip_ids=None):
    """
    Resolve both endpoints and derive status independently of caller assertions.

    When clip_ids is supplied, only members of the checked plan may originate links.
    """
    relation = link["relation"]
    if not isinstance(relation, str) or relation not in RELATIONS:
        raise ValueError("Unsupported relation")
    source, target = link["source"], link["target"]
    event = endpoint_event(store, db, draft, source)
    endpoint_event(store, db, draft, target)
    kinds, end = RELATIONS[relation]
    if source["kind"] not in kinds or target["kind"] != end:
        raise ValueError("Invalid relation direction")
    if source["kind"] == "clip" and clip_ids is not None and source["id"] not in clip_ids:
        raise ValueError("Clip is not in the checked plan. Read media_trace_links(scope) "
                         "or checkpoint the current plan with editorial.clip_ids.")
    status = "caller_claim"
    if relation == "accepts":
        if event["action"] != "accept" or event["target"] != target["id"]:
            raise ValueError("Unconfirmed proposal")
        status = "confirmed_intent"
    elif relation in ("co_occurs", "text_match"):
        status = "candidate"
    return dict(link, status=status)


def _check_request(links, revisions):
    """
    Reject malformed IDs and duplicate rows before comparing against previous versions.
    """
    if any(type(number) is not int or not 0 <= number < 2**63 for number in revisions):
        raise ValueError("Invalid revision")
    if not isinstance(links, list) or len(links) > 4096:
        raise ValueError("Expected at most 4096 links")
    ids = set()
    for link in links:
        if not isinstance(link, dict) or set(link) != {"id", "source", "target", "relation"}:
            raise ValueError("Expected id, source, target and relation")
        check_text(link["id"], "link id", 128)
        if link["id"] in ids:
            raise ValueError("Duplicate link id")
        ids.add(link["id"])


def _same_inputs(before, links):
    """
    Compare ordered link inputs for a retry, preserving JSON types and ignoring derived status.
    """
    if len(before) != len(links):
        return False
    return all(trace_rebuild.same_input(row, link) for row, link in zip(before, links))


def _stage(db, draft, number, revisions, inputs, verified):
    """
    Write an uncommitted root. Return False if storage differs from intended output.
    """
    rows, nodes = trace_rebuild.materialize(verified, key)
    root = db.execute("""INSERT INTO trace_versions(
        scope,snapshot,duration,revision,editor,legacy,plan,clips_checked)
        VALUES(?,?,?,?,?,?,?,1)""", (draft.key, draft.snapshot, draft.duration, number, *revisions)).lastrowid
    db.executemany("INSERT INTO trace_links VALUES(?,?,?,?,?)", ((root, *row) for row in rows))
    db.executemany("INSERT INTO trace_nodes VALUES(?,?,?,?)", ((root, *node) for node in nodes))
    if trace_rebuild.readback(db, root) != (rows, nodes):
        return False
    db.execute("INSERT INTO trace_builds VALUES(?,?,?)", (root, inputs, trace_rebuild.checksum((rows, nodes))))
    return True


def bind(store, draft, links, expected_revision, *, expected_editor_revision=0,
         expected_legacy_revision=0, expected_plan_revision=0):
    """
    Publish the full desired link set atomically, preserving old roots and identical revisions.

    Copy the four expected revisions from current_links. Defaults require zero.
    Only a plan revision of zero permits caller-defined clips. An empty list clears
    all links. Conflicts, invalid endpoints and failed verification raise ValueError.
    """
    expected = expected_editor_revision, expected_legacy_revision, expected_plan_revision
    _check_request(links, (expected_revision, *expected))
    with ledger.transaction(store, write=True) as db:
        meta = snapshot_meta(store, draft)
        _schema(db)
        prior = version(db, draft)
        current = prior["revision"] if prior else 0
        revisions = input_revisions(db, draft)
        if revisions != expected or current not in (expected_revision, expected_revision + 1):
            raise ValueError(_CONFLICT)
        inputs = trace_rebuild.input_key(meta, draft, revisions)
        before, fallback = trace_rebuild.previous(db, prior, inputs, revisions)
        if current != expected_revision:
            # A lost response may be retried only against the identical verified publication.
            if fallback or not _same_inputs(before, links):
                raise ValueError(_CONFLICT)
            return dict(revision=current, count=len(links), mode="unchanged", reason="identical", reused=len(links))
        ids = _clip_ids(db, draft, expected_plan_revision)
        validate = partial(_validated, store, db, draft, clip_ids=None if ids is None else set(ids))
        verified, mode, reason, reused = trace_rebuild.prepare(meta, links, before, fallback, validate, key)
        if mode == "unchanged":
            return dict(revision=current, count=len(links), mode=mode, reason=reason, reused=reused)
        number = current + 1
        db.execute("SAVEPOINT publish_trace")
        if not _stage(db, draft, number, revisions, inputs, verified):
            db.execute("ROLLBACK TO publish_trace")
            mode, reason, reused = "full", "verification_failed", 0
            if not _stage(db, draft, number, revisions, inputs, [validate(item) for item in links]):
                raise ValueError("Trace publication mismatch")
        db.execute("RELEASE publish_trace")
        if trace_rebuild.input_key(snapshot_meta(store, draft), draft, revisions) != inputs:
            raise ValueError("Snapshot changed during publication")
    return dict(revision=number, count=len(links), mode=mode, reason=reason, reused=reused)
