"""Read untrusted workspace and project annotations for an explicit draft review."""

import json

from voice_studio.graph import editor_ledger as ledger, editor_pages as pages
from voice_studio.graph.video_history import history_partition


def _events(db, draft, versions, offset, limit):
    """
    Seek by revision in each append-only stream without the ranking or window of recall.

    Preserve original provenance, target IDs and recorded statuses across snapshots.
    """
    rows = []
    for label, total in zip(("workspace", "project"), versions):
        if offset >= total:
            offset -= total
            continue
        project = draft.project if label == "project" else None
        partition = history_partition(draft.source, project)
        events = db.execute("""SELECT event_id, revision, snapshot_id, created_at, kind, role,
            source, text, start_ms, end_ms, boundaries_ms, target_id, status
            FROM events WHERE workspace=? AND sha=? AND revision>? ORDER BY revision LIMIT ?""",
            (*partition, offset, limit - len(rows)))
        for event in events:
            item = dict(event)
            if item["boundaries_ms"] is not None:
                item["boundaries_ms"] = json.loads(item["boundaries_ms"])
            item["journal"] = label
            item["needs_review"] = item["snapshot_id"] != draft.snapshot or not draft.available
            rows.append(item)
        offset = 0
        if len(rows) == limit:
            break
    return rows


def history(store, scope, limit=20, cursor=None):
    """
    Read 1–40 annotations at a time, shared workspace first, then the selected project.

    Return the review token only on the final nonempty page for an available source.
    Reject a continuation after either revision, the draft or its source changes.
    """
    if type(limit) is not int or not 1 <= limit <= 40:
        raise ValueError("Expected a history limit from 1 to 40")
    draft = ledger.resolve(store, **scope)
    with ledger.transaction(store) as db:
        versions = ledger.history_revisions(db, draft)
        total = sum(versions)
        editor = ledger.revision(db, draft)
        token = ledger.review_token(draft, editor, versions)
        start = pages.offset(cursor, token, total)
        events = _events(db, draft, versions, start, limit)
    end = start + len(events)
    if len(events) != min(limit, total-start):
        raise ValueError("History is incomplete")
    return dict(workspace=scope["workspace"], project=draft.project, draft=scope["draft"],
                snapshot_id=draft.snapshot, source_sha256=draft.source[1],
                revision=editor, legacy_revision=total, workspace_revision=versions[0],
                project_revision=versions[1], events=events, remaining=total-end,
                next=pages.continuation(token, end, total),
                review_token=token if total and end == total and draft.available else None,
                trust="Caller-reported notes only. Reviewing does not approve any edit.")
