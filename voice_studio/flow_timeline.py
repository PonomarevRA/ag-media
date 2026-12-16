"""Identify the longest exposed stages of a request without adding overlapping times."""
from collections import Counter
from functools import wraps
import os
from threading import Lock
from time import perf_counter

from voice_studio import inference_pilot as policy


def rank(intervals):
    """Split concurrent wall time equally. Keep actual exclusive time separate from this estimate."""
    changes = []
    for name, start, end in intervals:
        if end > start:
            changes.extend(((start, name, 1), (end, name, -1)))
    active = Counter()
    solo, total, shared = Counter(), Counter(), Counter()
    previous = 0.
    for stamp, name, delta in sorted(changes):
        span = stamp - previous
        if span > 0 and active:
            for task in active:
                total[task] += span
                shared[task] += span / len(active)
                if len(active) == 1:
                    solo[task] += span
        active[name] += delta
        if not active[name]:
            del active[name]
        previous = stamp
    return [dict(stage=name, elapsed_ms=round(total[name], 2), solo_ms=round(solo[name], 2),
                 share_ms=round(value, 2)) for name, value in shared.most_common()]


def profile_upload(fn):
    """Observe terminal stage events in this upload only. Keep the public report unchanged."""
    @wraps(fn)
    def measured(*args, **kwargs):
        """Forward progress as received, recording only stage names and monotonic intervals."""
        if not policy.enabled():
            return fn(*args, **kwargs)
        notify = kwargs.get("emit")
        start = perf_counter()
        intervals = []
        guard = Lock()

        def observe(event):
            """Use measured elapsedMs so intermediate running events cannot reset timers."""
            if event.get("cacheHit") is True:
                run.cached = True
            if event.get("state") in {"partial", "failed"}:
                run.partial = True
            name = event.get("stage")
            elapsed = event.get("elapsedMs")
            if isinstance(name, str) and isinstance(elapsed, (int, float)) and elapsed > 0:
                if event.get("state") in {"done", "partial", "failed"}:
                    end = 1000 * (perf_counter() - start)
                    # These are labels for a single camera and frame analysis operation.
                    label = "geometry+rhythm" if name in ("geometry", "rhythm") else name
                    with guard:
                        intervals.append((label, max(0, end-elapsed), end))
            if notify is not None:
                return notify(event)

        from voice_studio import runtime_policy
        language = args[1] if len(args) > 1 else kwargs.get("language")
        with runtime_policy.profile(start, language, kwargs) as run:
            kwargs["emit"] = observe
            result = fn(*args, **kwargs)
            wall = round(1000 * (perf_counter() - start), 2)
            if run.trial is not None:
                run.trial.finish(run, wall, result)
            if os.getenv("AG_MEDIA_FLOW_TIMELINE", "1") == "1":
                clock = run.timeline(intervals)
                policy.event("flow_timeline", wall_ms=wall, stages=rank(clock),
                             intervals=[[k, round(a, 2), round(b, 2)] for k,a,b in clock])
            return result

    return measured
