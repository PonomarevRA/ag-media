"""Bounded breadth-first traversal of one consistent editorial link version."""

from collections import deque
from copy import deepcopy
from dataclasses import dataclass, field
import json
from threading import Lock
from uuid import uuid4

from voice_studio.graph import editor_ledger as ledger
from voice_studio.graph.trace_coverage import mark_gaps
from voice_studio.graph.trace_links import (
    RELATIONS, bind, current_links, endpoint_event, input_revisions,
    key, links_at, revision, snapshot_meta, version,
)
from voice_studio.graph.trace_rebuild import is_current


__all__ = ["bind", "current_links", "links_at", "revision", "traverse"]
_CURSORS = {}
_LOCK = Lock()


@dataclass
class _Walk:
    """Keep only compact node keys and counters between pages, never caller-provided state."""

    queue: deque = field(default_factory=deque)
    seen: set = field(default_factory=set)
    gaps: set = field(default_factory=set)
    examined: int = 0
    depth_limited: bool = False


def _save(query, walk):
    """
    Retain a bounded number of resumable walks. Restart after process exit or eviction.
    """
    token = uuid4().hex
    with _LOCK:
        if len(_CURSORS) >= 64:
            del _CURSORS[next(iter(_CURSORS))]
        _CURSORS[token] = (query, walk)
    return token


def _resume(cursor, query):
    """
    Reject another scope, source, version or query and keep retries deterministic.
    """
    if isinstance(cursor, str):
        with _LOCK:
            saved = _CURSORS.get(cursor)
        if saved and saved[0] == query:
            return deepcopy(saved[1])
    raise ValueError("Invalid or stale trace cursor")


def _expand(db, root, walk, endpoint, level, direction, depth):
    """
    Queue a node once, counting depth only when there are further incident edges.
    """
    node = key(endpoint)
    if node in walk.seen:
        return
    walk.seen.add(node)
    row = db.execute("SELECT outgoing,incoming FROM trace_nodes WHERE root=? AND node=?",
                     (root, node)).fetchone()
    if not row:
        if endpoint["kind"] in ("claim", "clip"):
            raise ValueError("Unknown claim or clip in this version")
        return
    degree = row["outgoing" if direction == "trace" else "incoming"]
    if degree and level == depth:
        walk.depth_limited = True
    elif degree:
        walk.queue.append((node, level, 0, degree))


def _page(db, root, meta, walk, direction, relations, depth, budget, limit):
    """
    Read adjacency rows in stable order up to both limits, charging filtered edges too.
    """
    column, neighbor = ("source", "target") if direction == "trace" else ("target", "source")
    sql = f"""SELECT seq,payload FROM trace_links WHERE root=? AND {column}=? AND seq>?
              ORDER BY seq LIMIT ?"""
    edges = []
    while walk.queue and walk.examined < budget and len(edges) < limit:
        node, level, after, count = walk.queue.popleft()
        take = min(count, limit - len(edges), budget - walk.examined)
        rows = db.execute(sql, (root, node, after, take)).fetchall()
        if len(rows) != take:
            raise ValueError("Inconsistent trace index")
        if count > take:
            walk.queue.appendleft((node, level, rows[-1]["seq"], count - take))
        for row in rows:
            walk.examined += 1
            edge = json.loads(row["payload"])
            if relations is not None and edge["relation"] not in relations:
                continue
            edges.append(dict(edge, depth=level + 1))
            target = edge[neighbor]
            mark_gaps(meta, target, walk.gaps)
            # Return lexical and temporal leads, but never follow them as dependencies.
            if edge["status"] != "candidate":
                _expand(db, root, walk, target, level + 1, direction, depth)
    return edges


def _stop(walk, budget):
    """
    Distinguish a resumable page from a limited walk and an exhaustive negative result.
    """
    if walk.queue:
        return "edge_budget" if walk.examined == budget else "page"
    if walk.depth_limited:
        return "depth"
    if walk.gaps:
        return "incomplete_coverage"
    return "exhausted"


def _validate(direction, relations, depth, edge_budget, limit):
    """
    Accept only known directions, relation names and bounded exact integer limits.
    """
    if direction not in ("trace", "impact"):
        raise ValueError("Invalid trace direction")
    if relations is not None:
        if not isinstance(relations, list) or not relations or len(relations) > len(RELATIONS):
            raise ValueError("Expected a nonempty relation list")
        if any(not isinstance(r, str) or r not in RELATIONS for r in relations):
            raise ValueError("Unknown relation")
    for value, maximum in ((depth, 32), (edge_budget, 4096), (limit, 60)):
        if type(value) is not int or not 1 <= value <= maximum:
            raise ValueError("Invalid traversal limit")


def traverse(store, draft, origin, *, direction="trace", relations=None, depth=4,
             edge_budget=100, limit=30, cursor=None):
    """
    Follow exact typed links from origin in a pinned draft or reverse them for impact.

    The edge_budget spans all pages, including filtered rows. limit caps the current
    response. Resume with cursor and unchanged arguments. Only complete=true establishes
    exhaustion of these published links, never proof about unobserved media or actions.
    """
    _validate(direction, relations, depth, edge_budget, limit)
    meta = snapshot_meta(store, draft)
    with ledger.transaction(store) as db:
        return read_pinned(store, db, draft, meta, origin, direction=direction, relations=relations,
                           depth=depth, edge_budget=edge_budget, limit=limit, cursor=cursor)


def read_pinned(store, db, draft, meta, origin, *, direction, relations, depth, edge_budget, limit, cursor):
    """
    Traverse a checked publication within the caller's manifest and history transaction.

    Reject stale continuations and return no evidence for outdated or unverified roots.
    """
    row = version(db, draft)
    revisions = input_revisions(db, draft)
    editor, legacy, plan = revisions
    endpoint_event(store, db, draft, origin)
    versions = dict(snapshot_id=draft.snapshot, revision=row["revision"] if row else 0,
                    editor_revision=editor, legacy_revision=legacy, plan_revision=plan)
    if not is_current(row, revisions):
        if cursor is not None:
            raise ValueError("Stale trace cursor")
        return dict(versions, direction=direction, edges=[], examined=0, page_examined=0, next=None,
                    complete=False, stop="stale" if row else "unpublished")
    query = (str(store.root), draft.key, draft.duration, row["root"], versions,
             key(origin), direction, tuple(relations or ()), depth, edge_budget, limit)
    if cursor is not None:
        walk = _resume(cursor, query)
    else:
        walk = _Walk()
        if meta.get("provenance", {}).get("progress", {}).get("partial"):
            walk.gaps.add("partial_snapshot")
        mark_gaps(meta, origin, walk.gaps)
        _expand(db, row["root"], walk, origin, 0, direction, depth)
    previous = walk.examined
    edges = _page(db, row["root"], meta, walk, direction, relations, depth, edge_budget, limit)
    stop = _stop(walk, edge_budget)
    token = _save(query, walk) if stop == "page" else None
    return dict(versions, direction=direction, edges=edges, examined=walk.examined,
                page_examined=walk.examined - previous, edge_budget=edge_budget,
                next=token, stop=stop, complete=stop == "exhausted", coverage_gaps=sorted(walk.gaps))
