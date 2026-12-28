"""Select reusable proof rows from verified immutable graph publications."""

from collections import Counter, defaultdict
from hashlib import sha256
import json

from voice_studio.graph.trace_coverage import mark_gaps


# Bump on changes to evidence validation, link semantics or status attribution.
PRODUCER = "studio-trace/2"
MAX_AFFECTED = 1024
# Pilot limits from tools.trace_rebuild_profile. Above a quarter of the graph, prefer
# a full proof pass to expanding a potentially wide dependency closure.
MIN_LINKS = 16


def canonical(value):
    """
    Preserve JSON types and list order but ignore object key order.
    """
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def input_key(meta, draft, revisions):
    """
    Bind cached output to the complete analysis manifest, including model and settings.
    """
    record = [PRODUCER, draft.key, draft.duration, meta, revisions]
    return sha256(canonical(record).encode()).hexdigest()


def materialize(links, key):
    """
    Build deterministic link rows and degree counts with the supplied endpoint key.

    Sequence numbers preserve order and distinct link IDs preserve parallel facts.
    """
    outgoing, incoming = Counter(), Counter()
    rows = []
    for seq, item in enumerate(links, 1):
        source, target = key(item["source"]), key(item["target"])
        outgoing[source] += 1
        incoming[target] += 1
        rows.append((seq, source, target, canonical(item)))
    nodes = [(n, outgoing[n], incoming[n]) for n in sorted(outgoing.keys() | incoming.keys())]
    return rows, nodes


def readback(db, root):
    """
    Load all bounded rows in publication order, including the independently stored index.
    """
    rows = db.execute("SELECT seq,source,target,payload FROM trace_links WHERE root=? ORDER BY seq",
                      (root,))
    nodes = db.execute("SELECT node,outgoing,incoming FROM trace_nodes WHERE root=? ORDER BY node",
                       (root,))
    return [tuple(row) for row in rows], [tuple(row) for row in nodes]


def checksum(records):
    """
    Cover payloads, statuses, multiplicity, order and adjacency counts with one digest.
    """
    return sha256(canonical(records).encode()).hexdigest()


def is_current(row, revisions):
    """
    Require all three input revisions and evidence of membership for plan-bound roots.

    Older publications with a plan number can contain deleted clips even at that number.
    """
    if not row or "plan" not in row.keys():
        return False
    if (row["editor"], row["legacy"], row["plan"]) != revisions:
        return False
    return row["plan"] == 0 or ("clips_checked" in row.keys() and row["clips_checked"] == 1)


def previous(db, row, inputs, revisions):
    """
    Return reusable links or a full-rebuild reason for legacy, stale or damaged roots.
    """
    if not row:
        return [], "initial"
    if not is_current(row, revisions):
        return [], "versions_changed"
    saved = db.execute("SELECT inputs,digest FROM trace_builds WHERE root=?", (row["root"],)).fetchone()
    if not saved or saved["inputs"] != inputs:
        return [], "inputs_changed"
    records = readback(db, row["root"])
    if checksum(records) != saved["digest"]:
        return [], "mismatch"
    return [json.loads(record[3]) for record in records[0]], None


def _dependents(before, after, changed, key):
    """
    Follow reverse dependencies in the union, including deleted and replaced edges.

    A temporal or text match is only a lead. It never propagates a dependency.
    """
    reverse = defaultdict(set)
    affected = set()
    for edges in (before, after):
        for edge in edges:
            if edge["status"] == "candidate":
                continue
            source, target = key(edge["source"]), key(edge["target"])
            reverse[target].add(source)
            if edge["id"] in changed:
                affected.add(source)
    pending = list(affected)
    while pending:
        if len(affected) > MAX_AFFECTED:
            return None
        for dependent in reverse.get(pending.pop(), ()):
            if dependent not in affected:
                affected.add(dependent)
                pending.append(dependent)
    return affected


def _grounded(edges, key):
    """
    Require a path to measured evidence for every dependency endpoint in one version.

    A closed cycle without an observation cannot justify reuse. Check versions
    separately so a removed proof cannot fill a gap in the new graph.
    """
    parents = defaultdict(set)
    observations, required = set(), set()
    for edge in edges:
        if edge["status"] == "candidate":
            continue
        source, target = key(edge["source"]), key(edge["target"])
        parents[target].add(source)
        required.update((source, target))
        if edge["target"]["kind"] == "observation":
            observations.add(target)
    pending = list(observations)
    while pending:
        for parent in parents.get(pending.pop(), ()):
            if parent not in observations:
                observations.add(parent)
                pending.append(parent)
    return required.issubset(observations)


def _selection(meta, before, after, changed, key):
    """
    Choose a full rebuild on a gap, wide change or unbounded dependency closure.
    """
    if len(after) < MIN_LINKS:
        return None, "small"
    if len(changed) * 4 > len(after):
        return None, "wide"
    if meta.get("provenance", {}).get("progress", {}).get("partial"):
        return None, "partial"
    gaps = set()
    for edges in (before, after):
        if not _grounded(edges, key):
            return None, "incomplete_path"
        for edge in edges:
            mark_gaps(meta, edge["target"], gaps)
            if gaps:
                return None, "coverage"
    affected = _dependents(before, after, changed, key)
    if affected is None:
        return None, "closure_limit"
    dirty = set(changed)
    for edge in after:
        if edge["status"] != "candidate" and key(edge["source"]) in affected:
            dirty.add(edge["id"])
    if len(dirty) * 4 > len(after):
        return None, "wide"
    return dirty, "local"


def same_input(prior, edge):
    """
    Compare the incoming JSON edge with one verified record, excluding its derived status.
    """
    previous = {name: value for name, value in prior.items() if name != "status"}
    return canonical(edge) == canonical(previous)


def prepare(meta, links, before, fallback, validate, key):
    """
    Reuse only byte-equivalent inputs. Validate changed rows before inspecting topology.

    Return the ordered verified output, mode, reason and proof reuse count. Full mode
    is also the independent reference path, with no dependence on prior rows.
    """
    if fallback:
        return [validate(edge) for edge in links], "full", fallback, 0
    old = {edge["id"]: edge for edge in before}
    changed, after = set(), []
    for edge in links:
        prior = old.get(edge["id"])
        if prior and same_input(prior, edge):
            after.append(prior)
        else:
            changed.add(edge["id"])
            after.append(validate(edge))
    changed.update(old.keys() - {edge["id"] for edge in links})
    if not changed and before == after:
        return before, "unchanged", "identical", len(before)
    dirty, reason = _selection(meta, before, after, changed, key)
    reusable = 0
    for index, edge in enumerate(links):
        if edge["id"] in changed:
            continue
        if dirty is None or edge["id"] in dirty:
            after[index] = validate(edge)
        else:
            reusable += 1
    mode = "full" if dirty is None else "incremental"
    return after, mode, reason, reusable
