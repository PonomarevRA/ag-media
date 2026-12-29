"""Measure the longest compute chain in an observed schedule, without inventing wait edges."""

from math import isfinite


def critical_path(intervals, parents, wall_ms):
    """Return measured milliseconds along declared finish-to-start dependencies.

    Keep separate invocations of a recurring stage. An overlap, missing parent or
    uninstrumented gap is never charged as work on the dependent stage.
    """
    if not isfinite(wall_ms) or wall_ms < 0:
        raise ValueError("invalid wall clock")
    rows = []
    for name, start, end in intervals:
        if not isfinite(start) or not isfinite(end) or not 0 <= start < end <= wall_ms + .01:
            raise ValueError("invalid measured span")
        rows.append((name, start, end))
    rows.sort(key=lambda row: row[2])
    scores, predecessor = [], []
    covered = last = 0.
    for _, start, end in sorted(rows, key=lambda row: row[1]):
        covered += max(0., end - max(start, last))
        last = max(last, end)
    for i, (name, start, end) in enumerate(rows):
        upstream = parents.get(name, ())
        best = None
        for j in range(i):
            candidate, _, stop = rows[j]
            if stop <= start and candidate in upstream and (best is None or scores[j] > scores[best]):
                best = j
        predecessor.append(best)
        scores.append(end - start + (scores[best] if best is not None else 0.))
    node = max(range(len(rows)), key=scores.__getitem__, default=None)
    path = []
    while node is not None:
        name, start, end = rows[node]
        path.append({"stage": name, "start_ms": round(start, 2), "end_ms": round(end, 2)})
        node = predecessor[node]
    return {"path": path[::-1], "compute_ms": round(max(scores, default=0.), 2),
            "unobserved_ms": round(max(0., wall_ms - covered), 2)}
