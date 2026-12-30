"""Cooperative memory accounting for one PP-OCR worker in the isolated pilot."""

from contextlib import contextmanager
from contextvars import ContextVar
import json
import os
import sys

from voice_studio.core import memory_budget
from voice_studio.core.host_limits import MIB

_ACTIVE = ContextVar("pp_worker_reservation", default=None)


def estimate_mib() -> int:
    """Return the per-process estimate in MiB shared by retention and admission.

    An unset profile preserves Studio's legacy estimate. An invalid explicit
    profile raises ValueError before activation. Use a fresh process per profile.
    """
    raw = os.getenv("AC13_MEMORY_MIB", "512")
    if not raw.isascii() or not raw.isdecimal() or not 1 <= int(raw) < 2**31:
        raise ValueError("AC13_MEMORY_MIB must be a positive integer below 2**31")
    return int(raw)


def _trace(event, estimate, **values):
    """Append optional numerical diagnostics without interfering with worker IPC."""
    path = os.getenv("AC13_MEMORY_TRACE")
    if not path:
        return
    record = dict(event=event, pid=os.getpid(), estimate_mib=estimate, **values)
    flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags | getattr(os, "O_NONBLOCK", 0), 0o600)
        try:
            os.write(fd, (json.dumps(record) + "\n").encode("ascii"))
        finally:
            os.close(fd)
    except (OSError, ValueError):
        # A missing or read-only diagnostics directory cannot invalidate a crop.
        pass


def reservation():
    """Return the worker context or raise MemoryBudgetError on shared refusal.

    The returned context holds one lease until exit. Unprofiled launches
    retain Studio's original accounting without collecting peak samples.
    """
    estimate = estimate_mib()
    if "AC13_MEMORY_MIB" not in os.environ or sys.platform == "win32":
        return memory_budget.reserve(estimate)
    try:
        lease = memory_budget.reserve(estimate)
    except memory_budget.MemoryBudgetError as error:
        _trace("refused", estimate, available_mib=error.available_mib)
        raise
    return _observe(estimate, lease)


@contextmanager
def _observe(estimate, lease):
    """Expose the lease only to this worker during inference and idle waits."""
    with lease:
        _trace("reserved", estimate, charge_mib=lease.mib)
        token = _ACTIVE.set((estimate, lease))
        try:
            yield lease
        finally:
            _ACTIVE.reset(token)


def observe_pp_peak():
    """Publish the worker high-water mark before allowing another request.

    The OS counter includes short-lived buffers already freed by the model.
    Round up before charging. A failed publication must stop the worker.
    """
    active = _ACTIVE.get()
    if active is None:
        return
    import resource

    estimate, lease = active
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_bytes = rss if sys.platform == "darwin" else rss * 1024
    peak_mib = (peak_bytes + MIB - 1) // MIB
    lease.observe_peak(peak_mib)
    _trace("peak", estimate, peak_mib=peak_mib, charge_mib=lease.mib)
