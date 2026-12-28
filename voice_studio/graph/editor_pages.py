"""Bound complete editor replies in compact UTF-8 JSON bytes without splitting a row."""

from hashlib import sha256
import json


def size(value):
    """
    Measure the complete logical tool result, excluding the MCP transport envelope.
    """
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode())


def token(parts):
    """
    Bind a cursor to its query and revision. This digest grants no authority.
    """
    return sha256(json.dumps(parts, ensure_ascii=True).encode()).hexdigest()


def continuation(version, index, total):
    """
    Return a cursor for the first unread row or None at the end of the snapshot.
    """
    if index >= total:
        return None
    return {"offset": index, "token": token([version, index])}


def offset(cursor, version, total):
    """
    Reject out-of-range, foreign and stale cursors before serving any rows.
    """
    if cursor is None:
        return 0
    if isinstance(cursor, dict):
        index = cursor.get("offset")
        if type(index) is int and 0 <= index < total and cursor == continuation(version, index, total):
            return index
    raise ValueError("Invalid or stale continuation")


def fit(start, stop, budget, render):
    """
    Choose a complete page by its encoded size, including any continuation metadata.

    Probe growing prefixes so large histories never need serialization all at once.
    Return the start offset when even one row cannot fit. The caller supplies the retry.
    """
    good = start
    step = 1
    while good < stop:
        end = min(stop, good + step)
        if size(render(end)) > budget:
            break
        good = end
        step *= 2
    if good == stop:
        return good
    while end - good > 1:
        middle = (good + end) // 2
        if size(render(middle)) <= budget:
            good = middle
        else:
            end = middle
    return good
