"""Local OCR changes warrant inspection, even when most of the screen is unchanged."""

from collections import defaultdict


def _regions(rows):
    """Bucket by normalized geometry, discarding ambiguous collisions during comparison."""
    result = defaultdict(list)
    for row in rows:
        if row.box:
            key = tuple(round(x * 50) for x in row.box)
            result[key].append(row)
    return result


def changes(previous, current):
    """Report one-to-one local replacements without exposing labels or inferring input."""
    before_ms, old_rows = previous
    after_ms, new_rows = current
    old, new = _regions(old_rows), _regions(new_rows)
    for key, rows in old.items():
        if len(rows) != 1 or len(new.get(key, ())) != 1:
            continue
        left, right = rows[0], new[key][0]
        if left.caption == right.caption:
            continue
        yield dict(beforeMs=before_ms, afterMs=after_ms, beforeId=left.key, afterId=right.key,
                   beforeBox=left.box, afterBox=right.box, status="review", action="unknown",
                   outcome="unknown", basis="local-text-change")


def transient(previous, current, following):
    """Require the extra label to disappear again across three uninterrupted samples."""
    before_ms, old_rows = previous
    middle_ms, rows = current
    after_ms, new_rows = following
    old = {r.caption for r in old_rows}
    new = {r.caption for r in new_rows}
    if old != new or not old.issubset(r.caption for r in rows):
        return
    for item in rows:
        if item.box and item.caption not in old:
            yield dict(beforeMs=before_ms, timeMs=middle_ms, afterMs=after_ms,
                       nodeId=item.key, box=item.box, status="review", action="unknown",
                       outcome="unknown", basis="single-sample-text")


def region_events(frames, steps, limit=60):
    """Keep review hints separate from visits, ignoring gaps and scroll discontinuities."""
    pairs = list(frames.items())
    hints = []
    total = 0
    for i in range(1, len(pairs)):
        if steps[i] != "stable":
            continue
        sources = [changes(pairs[i-1], pairs[i])]
        if i >= 2 and steps[i-1] == "stable":
            sources.append(transient(pairs[i-2], pairs[i-1], pairs[i]))
        for candidates in sources:
            for entry in candidates:
                total += 1
                if len(hints) < limit:
                    hints.append(entry)
    return {"items": hints, "omitted": total - len(hints)}
