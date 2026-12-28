"""A short context and a separate audit trail from one consistent history revision."""

from copy import deepcopy
import json

from voice_studio.graph import editor_ledger as ledger, editor_pages as pages, editor_projection_cache as cache


def _state(db, draft):
    """Reduce decisions in first-field order. Proposals cannot replace an approved value."""
    active, pending = {}, {}
    reviewed = {"workspace": 0, "project": 0}
    if ledger.table(db, "editor_events"):
        rows = db.execute("""SELECT revision,event_id,action,snapshot,duration,object_id,field,
                                    value,target,legacy_revision,original
                             FROM editor_events WHERE scope=? ORDER BY revision""", (draft.key,))
        for row in rows:
            action = row["action"]
            if action == "review_legacy":
                if row["snapshot"] == draft.snapshot and row["duration"] == draft.duration:
                    # Old review rows covered only the original shared journal.
                    versions = json.loads(row["value"]) if row["value"] else None
                    reviewed = versions or {"workspace": row["legacy_revision"], "project": 0}
                continue
            key = row["object_id"], row["field"]
            active.setdefault(key, None)
            if action == "propose":
                pending[row["event_id"]] = row
            else:
                pending.pop(row["target"], None)
                if action in ("accept", "set", "cancel"):
                    active[key] = row
    return active, pending, reviewed


def _item(row, draft):
    """Keep provenance outside the prompt and label incompatible observations."""
    return {"object_id": row["object_id"], "field": row["field"], "value": json.loads(row["value"]),
            "event_id": row["event_id"], "revision": row["revision"],
            "stale": (row["snapshot"] != draft.snapshot or row["duration"] != draft.duration
                      or not draft.available)}


def projection(db, draft):
    """
    Compute the full editorial state independently of the paged audit reader.

    Workspace notes are advisory. Only unreviewed notes scoped to this project
    block an edit. Acknowledgement applies to the exact snapshot and output clock.
    """
    return _project(db, draft, ledger.revision(db, draft), ledger.history_revisions(db, draft),
                    ledger.plan_revision(db, draft))


def _project(db, draft, revision, history, plan_revision):
    """
    Reduce the caller's pinned history once, preserving decisions in first-field order.
    """
    workspace, project = history
    legacy = workspace + project
    active, pending, reviewed = _state(db, draft)
    live, stale, proposals = [], [], []
    for row in active.values():
        if row is None or row["action"] == "cancel":
            continue
        item = _item(row, draft)
        (stale if item["stale"] else live).append(item)
    grouped = {}
    for row in pending.values():
        item = _item(row, draft)
        key = row["object_id"], row["field"]
        latest = active[key]
        item["outdated"] = row["original"] != (latest["event_id"] if latest else None)
        if not item["outdated"] and not item["stale"]:
            grouped.setdefault(key, set()).add(row["value"])
        proposals.append(item)
    problems = []
    if not draft.available:
        problems.append("source_unavailable")
    # Unscoped notes are visible for review but cannot bind every project on the same source.
    if project != reviewed["project"]:
        problems.append("unreviewed_legacy")
    if stale:
        problems.append("stale_decision")
    conflicts = [list(key) for key, values in grouped.items() if len(values) > 1]
    if conflicts:
        problems.append("conflicting_proposals")
    if grouped:
        problems.append("pending_proposals")
    return dict(revision=revision, legacy_revision=legacy, plan_revision=plan_revision,
                version=pages.token([draft.key, draft.snapshot, draft.duration, draft.available, revision, legacy, plan_revision]),
                decisions=live, stale=stale, proposals=proposals, conflicts=conflicts,
                problems=problems, history=dict(workspace_revision=workspace, project_revision=project,
                                                reviewed=reviewed))


def _line(item):
    """JSON escaping prevents one field from inserting a second line of instructions."""
    parts = [item["object_id"], item["field"], item["value"]]
    return json.dumps(parts, ensure_ascii=False, separators=(",", ":"))


def _read(store, scope):
    """
    Share a materialized projection between pages while the journal snapshot is unchanged.

    Check the last event ID as well as the revision to distinguish a restored database
    with a different event at the same position. Read all inputs in one transaction.
    Validation and writes still reduce their own transaction without this cache.
    """
    draft = ledger.resolve(store, **scope)
    with ledger.transaction(store) as db:
        if not ledger.table(db, "editor_events"):
            return projection(db, draft)
        head = db.execute("""SELECT revision, event_id FROM editor_events
                             WHERE scope=? ORDER BY revision DESC LIMIT 1""", (draft.key,)).fetchone()
        if head is None:
            return projection(db, draft)
        history = ledger.history_revisions(db, draft)
        plan = ledger.plan_revision(db, draft)
        key = draft, head["revision"], head["event_id"], history, plan
        state = cache.get(store, key)
        if state is not None:
            return state
        state = _project(db, draft, head["revision"], history, plan)
    state["proposals"].sort(key=lambda item: item["stale"] or item["outdated"])
    cache.remember(store, key, state)
    return state


def _queue(state, start, end):
    """
    Page proposals independently of the decision stream and its edit validation token.
    """
    rows = state["proposals"]
    version = ["proposals", state["version"]]
    return dict(proposals=rows[start:end], proposals_total=len(rows), proposals_remaining=len(rows) - end,
                proposals_next=pages.continuation(version, end, len(rows)))


def proposals(store, scope, budget=8192, cursor=None):
    """
    Read pending proposals in compact JSON bytes. A retry never consumes an oversized row.

    Continue from a proposal preview or a standalone queue page. Any change to scope,
    decisions, history, source availability or plan invalidates a saved cursor.
    """
    if type(budget) is not int or not 1024 <= budget <= 65536:
        raise ValueError("Expected a 1024–65536 byte queue budget")
    state = _read(store, scope)
    total = len(state["proposals"])
    start = pages.offset(cursor, ["proposals", state["version"]], total)

    def render(end):
        """
        Include the decision revision needed to confirm one selected event.
        """
        return dict(_queue(state, start, end), revision=state["revision"], retry=None)

    end = pages.fit(start, total, budget, render)
    page = render(end)
    if end == start and start < total:
        page["retry"] = page["proposals_next"]
        page["proposals_next"] = None
        page["minimum_bytes"] = pages.size(render(start + 1))
    # Only the visible page belongs to the caller. Keep cached rows private.
    return deepcopy(page)


def _decisions(state, start, budget, preview):
    """
    Reserve space for required metadata and separate cursors before filling optional fields.

    Small legacy budgets still bound only text below the minimum JSON envelope size.
    """
    rows = state["decisions"]
    total = len(rows)
    limit = max(1024, budget)
    lines = []
    used = 0
    for index in range(start, total):
        line = _line(rows[index])
        used += len(line.encode()) + int(bool(lines))
        if used > budget:
            break
        lines.append(line)
    base = {name: state[name] for name in ("revision", "legacy_revision", "plan_revision", "problems")}
    if state["legacy_revision"]:
        base["history"] = state["history"]
    base.update(_queue(state, 0, 0))
    if not preview:
        base["proposals_next"] = None
    base.update(offset=start, total=total, retry=None, missing=[], stale=[], conflicts=[],
                stale_omitted=len(state["stale"]), conflicts_omitted=len(state["conflicts"]),
                proposals_omitted=len(state["proposals"]))

    def render(end):
        """
        Only a complete and unblocked decision stream can issue an edit version.
        """
        incomplete = end < total or bool(state["problems"])
        return dict(base, decisions=rows[start:end], text="\n".join(lines[:end-start]),
                    remaining=total-end, incomplete=incomplete, version=None if incomplete else state["version"],
                    next=pages.continuation(state["version"], end, total))

    end = pages.fit(start, start + len(lines), limit, render)
    result = render(end)
    if end == start and start < total:
        if not lines:
            lines.append(_line(rows[start]))
        required = pages.size(render(start + 1))
        result["minimum_bytes"] = required if required > 1024 else len(lines[0].encode())
        result["retry"] = result["next"]
        result["next"] = None
    return result, end


def _preview(page, state, end, budget, first):
    """
    Fill the remaining bytes with a queue preview and bounded audit hints.

    Only the first context page starts the proposal stream. Later decision pages
    cannot duplicate its entries or advance a separately resumed queue.
    """
    if first and state["proposals"]:
        def render(count):
            """
            Account for the moving queue cursor and the legacy omitted count.
            """
            queue = _queue(state, 0, count)
            return dict(page, **queue, proposals_omitted=queue["proposals_remaining"])

        count = pages.fit(0, min(40, len(state["proposals"])), budget, render)
        page.update(render(count))

    missing = [[item["object_id"], item["field"]] for item in state["decisions"][end:end+40]]
    remaining = budget - pages.size(page)
    for name, rows in (("missing", missing), ("stale", state["stale"]), ("conflicts", state["conflicts"])):
        for row in rows[:40]:
            cost = pages.size(row) + int(bool(page[name]))
            if cost > remaining:
                break
            page[name].append(row)
            remaining -= cost
        if name != "missing":
            page[name + "_omitted"] = len(rows) - len(page[name])


def context(store, scope, budget=8192, cursor=None):
    """
    Read the decision page and a separate queue preview for the exact draft scope.

    Budget limits both UTF-8 prompt text and compact JSON, with a 1024-byte floor
    for JSON. A stale cursor raises ValueError. Retry oversized decisions at minimum_bytes.
    """
    if type(budget) is not int or not 64 <= budget <= 65536:
        raise ValueError("Expected a 64–65536 byte prompt budget")
    state = _read(store, scope)
    start = pages.offset(cursor, state["version"], len(state["decisions"]))
    page, end = _decisions(state, start, budget, cursor is None)
    _preview(page, state, end, max(1024, budget), cursor is None)
    # Only the visible page belongs to the caller. Keep cached rows private.
    return deepcopy(page)
