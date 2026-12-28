"""Parallelize pixel reads within one layout pass. Keep decisions on the owner thread."""
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
import os

from voice_studio.mod_runtime import submit_with_context

_CURRENT = ContextVar("layout_workers", default=None)


@contextmanager
def panel_workers(pool):
    """Borrow the idle edge executor only after both UI observers have finished."""
    if pool is None or os.getenv("AG_DAG_PANEL_READS") != "1":
        yield
        return
    token = _CURRENT.set(pool)
    try:
        yield
    finally:
        _CURRENT.reset(token)


def geometry_enabled():
    """Allow one bounded edge buffer only in a scheduled pilot layout."""
    return _CURRENT.get() is not None and os.getenv("AG_DAG_GEOMETRY_REUSE") == "1"


def _read(fn, row):
    """Prevent nested work from waiting on the same pool."""
    token = _CURRENT.set(None)
    try:
        return fn(*row)
    finally:
        _CURRENT.reset(token)


def ordered(fn, rows):
    """Bound outstanding image results to two and drain them before leaving the folder."""
    pool = _CURRENT.get()
    if pool is None:
        for row in rows:
            yield fn(*row)
        return
    pending = deque()
    try:
        for row in rows:
            pending.append(submit_with_context(pool, _read, fn, row))
            if len(pending) == 2:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()
    finally:
        for job in pending:
            if not job.cancel():
                job.exception()
