"""Identify the longest exposed stages of a request without adding overlapping times."""
from collections import Counter
from functools import wraps
import os
from threading import Lock
from time import perf_counter

from voice_studio.core import container_sdk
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
            if name == "whisper" and event.get("state") == "done":
                run.speech_done.set()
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
            if run.stream is not None:
                run.stream.finish(run, wall, result)
            if os.getenv("AG_MEDIA_FLOW_TIMELINE", "1") == "1":
                clock = run.timeline(intervals)
                if container_sdk.allowed() and os.getenv("AG_DAG_PROFILE") == "1":
                    report_critical_path(clock, wall)
                policy.event("flow_timeline", wall_ms=wall, stages=rank(clock),
                             intervals=[[k, round(a, 2), round(b, 2)] for k,a,b in clock])
            return result

    return measured


# Only dependencies observed as finish-to-start in this request contribute.
# The speculative scene never depends on diarization or speaker review.
_DAG = {
    "audio": ("source-probe",), "shared-decode": ("source-probe",),
    "whisper": ("audio",), "diarization": ("audio",),
    "whisper-recovery": ("whisper",),
    "dialogue-pauses": ("whisper", "whisper-recovery", "diarization"),
    "audio-layers": ("dialogue-pauses", "whisper", "whisper-recovery", "diarization"),
    "light-asd": ("dialogue-pauses", "whisper", "whisper-recovery", "diarization"),
    "yunet": ("light-asd",), "speaker-review": ("yunet", "light-asd"),
    "person-layer": ("speaker-review", "yunet"),
    "scene-scan": ("shared-decode", "source-probe"),
    "face-preload": ("shared-decode", "source-probe"),
    "early_decode": ("scene-scan",), "earlyUi": ("early_decode",), "earlyObjects": ("early_decode",),
    "scene": ("scene-scan", "early_decode", "face-preload", "earlyUi", "earlyObjects"),
    "geometry+rhythm": ("scene-scan", "light-asd"),
    "voice-profiles": ("scene", "person-layer", "speaker-review", "audio-layers"),
    "dialogue-audit": ("voice-profiles",),
    "object-review": ("scene", "dialogue-audit", "person-layer"),
}


def report_critical_path(clock, wall):
    """Report a lower bound from measured work and mark gaps without rescheduling."""
    try:
        from ag_container.critical_path import critical_path
        metrics = critical_path(clock, _DAG, wall)
    except (ImportError, ValueError):
        policy.event("dag_unavailable")
        return
    policy.event("dag_critical_path", wall_ms=wall, **metrics)
