"""Coordinate CPU-heavy stages and monitor changes within a single local upload."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import Condition, Event, Lock
from time import perf_counter
import os

from voice_studio.core import container_sdk
from voice_studio import inference_pilot as pilot
from voice_studio.core.analysis_cancel import check_cancelled, POLL_SECONDS

_CURRENT = ContextVar("upload_policy", default=None)
SWITCHES = {"scene":"AG_MEDIA_SCENE_OVERLAP", "frames":"AG_MEDIA_FRAME_SHARE",
            "wide":"AG_MEDIA_GEOMETRY_EXTRA"}


class CpuGate:
    """Serialize geometry with Light-ASD across uploads, yielding priority to waiting speakers."""

    def __init__(self):
        """A stage owns one slot, including its internal parallel workers."""
        self.changed = Condition()
        self.active = False
        self.waiting = 0

    @contextmanager
    def hold(self, speaker):
        """Poll cancellation while queued and always wake peers after cancellation or failure."""
        with self.changed:
            self.waiting += int(speaker)
            try:
                while self.active or (not speaker and self.waiting):
                    check_cancelled()
                    self.changed.wait(POLL_SECONDS)
                check_cancelled()
                self.active = True
            finally:
                self.waiting -= int(speaker)
                self.changed.notify_all()
        try:
            yield
        finally:
            with self.changed:
                self.active = False
                self.changed.notify_all()


_GATE = CpuGate()


@contextmanager
def protected(label):
    """Track actual operation and queue time separately from the UI's stage timer."""
    if not pilot.enabled():
        yield
        return
    requested = perf_counter()
    with _GATE.hold(label == "asd"):
        started = perf_counter()
        try:
            yield
        finally:
            ended = perf_counter()
            run = _CURRENT.get()
            # Light-ASD already emits its precise compute timer without the nested YuNet stage.
            if run and label == "geometry":
                run.span(label, started, ended)
            pilot.event("cpu_gate", stage=label, queue_ms=round(1000*(started-requested), 2),
                        compute_ms=round(1000*(ended-started), 2))


def protect_asd():
    """Acquire only after the visual slot and before dispatching Light-ASD."""
    return protected("asd")


def enabled(name):
    """Apply opt-outs and the current immutable cohort choice in copied thread contexts."""
    if not pilot.enabled() or os.getenv(SWITCHES[name], "1") != "1":
        return False
    run = _CURRENT.get()
    return bool(run and name in run.allowed)


def elapsed_ms(name):
    """Measure time since the first use, excluding a rejected prediction."""
    run = _CURRENT.get()
    if run is None:
        return 0
    with run.lock:
        if name not in run.started or name in run.rejected:
            return 0
        return (perf_counter() - run.started[name]) * 1000


def used(name):
    """Ignore proposals that never progressed to real work."""
    run = _CURRENT.get()
    if run:
        with run.lock:
            run.applied.add(name)
            run.started.setdefault(name, perf_counter())


def reject(name, reason):
    """A failed optimization must never disable its underlying analysis layer."""
    run = _CURRENT.get()
    if run:
        with run.lock:
            run.rejected.add(name)
        pilot.event("runtime_reject", feature=name, reason=reason)


def span(name, started, ended):
    """Accept a real monotonic interval from a copied worker context."""
    run = _CURRENT.get()
    if run:
        run.span(name, started, ended)


@dataclass
class Upload:
    """Collect data for one request only, without retaining speech, images or file names."""
    start: float
    options: str
    allowed: set = field(default_factory=set)
    applied: set = field(default_factory=set)
    started: dict = field(default_factory=dict)
    rejected: set = field(default_factory=set)
    lock: object = field(default_factory=Lock)
    actual: list = field(default_factory=list)
    trial: object = None
    stream: object = None
    speech_done: Event = field(default_factory=Event)
    cached: bool = False
    partial: bool = False

    def span(self, name, started, ended):
        """Record the actual worker interval independently of delayed progress publication."""
        first = max(0, (started - self.start)*1000)
        last = (ended - self.start)*1000
        if last > first:
            with self.lock:
                self.actual.append((name, first, last))

    def timeline(self, stages):
        """Replace deferred progress clocks with true compute intervals; keep failed retries."""
        replaces = {"geometry": "geometry+rhythm"}
        if "scene" not in self.rejected:
            replaces["full_scene"] = "scene"
        omit = {replaces.get(name) for name, _, _ in self.actual}
        result = [row for row in stages if row[0] not in omit]
        for name, first, last in self.actual:
            result.append((replaces.get(name, name), first, last))
        return sorted(result, key=lambda row: row[1])


@contextmanager
def profile(start, language, selections):
    """Give each upload isolated decisions, including when the previous one was cancelled."""
    from voice_studio.regression_guard import options_key
    state = Upload(start, options_key(language, selections))
    token = _CURRENT.set(state)
    try:
        yield state
    finally:
        _CURRENT.reset(token)
        if state.stream is not None:
            state.stream.close()


def speech_signal():
    """Share only a completion signal with prospective video workers of this upload."""
    run = _CURRENT.get()
    return run.speech_done if run is not None else Event()


def current_stream():
    """Return the tuning trial for this upload, if one was admitted."""
    run = _CURRENT.get()
    return run.stream if run is not None else None


def mark_layer(reused, complete):
    """Do not train on cached or incomplete work even when no progress callback is installed."""
    run = _CURRENT.get()
    if run:
        with run.lock:
            run.cached |= bool(reused)
            run.partial |= not complete


def bind(source_hash, revision, selective):
    """Reuse the cache's existing input digest before any speculative work starts."""
    run = _CURRENT.get()
    if not run or selective or run.trial is not None:
        return
    from voice_studio.regression_guard import Trial, key
    from voice_studio.graph.media_stage_cache import LAYER_ENV, layer_fingerprint
    try:
        # The cache intentionally invalidates individual layers. For whole-upload
        # comparisons include their omitted options and provider selections too.
        providers = {name:layer_fingerprint(name) for name in LAYER_ENV}
        names = {var for variables in LAYER_ENV.values() for var in variables}
        names.add("VOICE_SCENE_SCAN_DELAY")
        revision = key([revision, providers, {name:os.getenv(name) for name in names}])
        requested = sorted(k for k,v in SWITCHES.items() if os.getenv(v, "1") == "1")
        run.trial = Trial(source_hash, revision, run.options, requested)
        run.allowed = set(run.trial.allowed)
        if container_sdk.allowed() and os.getenv("AG_DAG_AUTO") == "1":
            from voice_studio.stream_tuning import begin
            run.stream = begin(run.trial)
    except (OSError, ValueError, TypeError) as exc:
        pilot.event("guard_unavailable", reason=type(exc).__name__)
