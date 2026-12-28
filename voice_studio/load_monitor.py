"""Measure one upload and bound work at existing scheduling boundaries."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import os
import sys
from threading import Condition, Event, Thread
from time import monotonic

from voice_studio import inference_pilot as pilot
from voice_studio.core.analysis_cancel import check_cancelled, POLL_SECONDS
from voice_studio.core.media_resources import host_memory_mib, resource_override
from voice_studio.load_control import LoadControl
from voice_studio.stream_resources import host_root, tree_mib

CURRENT = ContextVar("studio_load_monitor", default=None)


@lru_cache(maxsize=1)
def _apple_sensor():
    """Bind the public NSProcessInfo API once without a shell or a PyObjC dependency."""
    import ctypes as c
    foundation = c.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
    objc = c.CDLL("/usr/lib/libobjc.A.dylib")
    lookup = c.CFUNCTYPE(c.c_void_p, c.c_char_p)
    cls = lookup(("objc_getClass", objc))(b"NSProcessInfo")
    selector = lookup(("sel_registerName", objc))
    send = c.CFUNCTYPE(c.c_void_p, c.c_void_p, c.c_void_p)(("objc_msgSend", objc))
    state = c.CFUNCTYPE(c.c_long, c.c_void_p, c.c_void_p)(("objc_msgSend", objc))
    info = send(cls, selector(b"processInfo")) if cls else None
    thermal = selector(b"thermalState")
    supports = c.CFUNCTYPE(c.c_bool, c.c_void_p, c.c_void_p, c.c_void_p)(("objc_msgSend", objc))
    if not info or not supports(info, selector(b"respondsToSelector:"), thermal):
        raise OSError("thermal state unavailable")
    # Retain the library handles for the lifetime of the function pointers.
    return foundation, objc, state, info, thermal


def thermal_state():
    """Treat an unsupported platform or missing sensor as unknown, never as cool."""
    if sys.platform == "darwin":
        try:
            _, _, state, info, thermal = _apple_sensor()
            value = state(info, thermal)
            if 0 <= value <= 3:
                return ("nominal", "fair", "serious", "critical")[value]
        except (OSError, AttributeError, TypeError, ValueError):
            pass
    return "unknown"


def target_mib():
    """Respect lower application or user ceilings, reserving half the host for other work."""
    memory = resource_override("VOICE_MEMORY_MIB", host_memory_mib())
    target = max(1, memory // 2)
    for key in ("AG_MEMORY_BUDGET_MIB", "AG_DAG_RSS_MIB", "AG_MEDIA_RSS_TARGET_MIB"):
        target = resource_override(key, target)
    return target


class UploadLoad:
    """Own bounded, content-free telemetry for a single upload."""

    def __init__(self):
        """Snapshot the root on the Studio thread, before polling begins."""
        self.root = host_root()
        self.policy = LoadControl(target_mib())
        self.stop = Event()
        self.current = None
        self.worst = "unknown"

    def sample(self):
        """Refresh the immutable admission decision without interrupting active workers."""
        try:
            rss = tree_mib(self.root)
        except (OSError, ValueError, ImportError):
            rss = None
        heat = thermal_state()
        levels = ("unknown", "nominal", "fair", "serious", "critical")
        if levels.index(heat) > levels.index(self.worst):
            self.worst = heat
        self.current = row = self.policy.observe(monotonic(), rss, heat)
        pilot.event("load_sample", rss_mib=row.rss_mib, thermal=heat, slots=row.slots,
                    reason=row.reason, sustained=row.sustained, target_mib=self.policy.target,
                    calibrated_mib=self.policy.reserve)

    def poll(self):
        """Sample off the critical path while this upload owns the observer."""
        while not self.stop.wait(2):
            self.sample()

    def report(self):
        """Separate the initial and sustained workloads for local qualification."""
        p = self.policy
        pilot.event("load_profile", samples=p.samples, warm_samples=p.warm_samples,
                    peak_mib=p.peak, sustained_peak_mib=p.warm_peak,
                    worst_thermal=self.worst, limited=p.limited, target_mib=p.target,
                    elapsed_s=round(p.last - p.start, 2))


@contextmanager
def observe_load(video):
    """Scope a sampler to the whole video, including long bounded uploads and cancellation."""
    if (not video or not pilot.enabled() or os.getenv("AG_MEDIA_SUSTAINED") != "1"
            or os.getenv("AG_MEDIA_USE_CONTAINER") == "0" or CURRENT.get() is not None):
        yield
        return
    load = UploadLoad()
    load.sample()
    thread = Thread(target=load.poll, name="studio-load", daemon=True)
    thread.start()
    token = CURRENT.set(load)
    try:
        yield
    finally:
        CURRENT.reset(token)
        load.stop.set()
        thread.join()
        load.report()


def capacity(width):
    """Narrow optional parallelism without ever widening an existing user limit."""
    load = CURRENT.get()
    if load is None:
        return width
    return min(width, load.current.slots)


class ScoringGate:
    """Apply changed limits between windows while keeping every scan on its original lane."""

    def __init__(self, width):
        """Fix the upper bound to the workers admitted by the original scheduler."""
        self.width = width
        self.active = 0
        self.condition = Condition()

    def __enter__(self):
        """Wait for a slot with cancellation checks, so shrinking can drain safely."""
        with self.condition:
            while self.active >= capacity(self.width):
                check_cancelled()
                self.condition.wait(POLL_SECONDS)
            check_cancelled()
            self.active += 1
            if CURRENT.get() is not None:
                pilot.event("load_admit", active=self.active, slots=capacity(self.width))
        return self

    def __exit__(self, *_):
        """Wake queued work after both successful and failed inference."""
        with self.condition:
            self.active -= 1
            self.condition.notify_all()
