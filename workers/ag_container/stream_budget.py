"""Bound cache retention and select a measured strategy under a shared RSS goal."""
from dataclasses import dataclass
from math import isfinite
from statistics import median


@dataclass(frozen=True)
class PoolPlan:
    """MiB for optional retained data, plus a request to retire unused models."""

    cache_mib: int
    retire_idle: bool


def pool_plan(ceiling, available, target, resident, pending):
    """Keep headroom for native work, never increase either the job or cache limit.

    All inputs are nonnegative MiB. Unknown RSS retains only a small working set.
    Native memory predictions are advisory, not a hard limit on process allocation.
    """
    if any(type(n) is not int or n < 0 for n in (ceiling, available, target, pending)):
        raise ValueError("invalid memory budget")
    if resident is not None and (type(resident) is not int or resident < 0):
        raise ValueError("invalid resident size")
    free = min(available, target - (resident or 0))
    headroom = max(0, free - pending)
    reserve = max(64, target // 12)
    cache = min(ceiling, available // 64, headroom // 8, target // 128)
    if resident is None or headroom < reserve:
        cache = min(cache, 16)
    return PoolPlan(cache, headroom < reserve)


def strategy(history, candidates, target_mib, *, margin=0.035):
    """Compare recent, qualified elapsed-ms/RSS pairs against the first safe baseline.

    A candidate exceeding the budget is suspended for this calibration epoch.
    Explore twice before preferring small differences. The caller only supplies
    measurements for matching input, code, hardware, settings and quality.
    """
    if not candidates or not isfinite(target_mib) or target_mib <= 0 or not 0 <= margin < 1:
        raise ValueError("invalid strategy constraints")
    safe, pending, fallback = [], [], []
    for option in candidates:
        rows = history.get(option, [])
        valid = [(ms, rss) for ms, rss in rows
                 if 0 < ms < 86400000 and 0 < rss < 2**30]
        if not valid:
            pending.append((0, option))
            continue
        recent = valid[-3:]
        peak = max(rss for _, rss in recent)
        fallback.append((peak, option))
        if peak > target_mib:
            continue
        if len(recent) < 2:
            pending.append((len(recent), option))
        safe.append((median(ms for ms, _ in recent), option))
    if pending:
        return min(pending, key=lambda row: row[0])[1]
    if not safe:
        return min(fallback)[1]
    fastest, candidate = min(safe)
    reference, default = safe[0]
    return candidate if fastest < reference * (1 - margin) else default
