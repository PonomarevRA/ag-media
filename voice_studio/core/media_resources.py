"""Plan CPU and memory for concurrent local media inference."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
import os
from voice_studio.core import host_limits
from voice_paths import RUNTIME_DIR, ensure_temporary_root
from threading import Lock
from time import monotonic, sleep

try:
    import fcntl
except ImportError:
    fcntl = None

SLOT = RUNTIME_DIR / ".media-analysis-slot"
LOCAL_SLOT = Lock()
IN_BATCH = ContextVar("media_analysis_budget_held", default=False)


@dataclass(frozen=True)
class MediaResources:
    """Describe the available CPU threads and RAM for one media analysis."""

    threads: int
    memory_mib: int

    def speech(self, parallel):
        """Reserve two Sherpa workers during parallel ASR and space for live work."""
        parallel = parallel and self.threads >= 6 and self.memory_mib >= 4096
        reserve = 2 if self.threads >= 6 else 0
        threads = min(8, max(1, self.threads - reserve - (2 if parallel else 0)))
        return threads, parallel


def _ceiling(name):
    """
    Read a configured resource limit.

    Args:
        name: Environment variable containing a positive decimal integer.

    Returns:
        The limit, or None for missing, invalid or disabled overrides.
    """
    value = os.environ.get(name, "")
    if len(value) > 8 or not value.isascii() or not value.isdecimal():
        return None
    return int(value) or None


def resource_override(name, detected):
    """Apply a positive ceiling without requesting more than the detected resources."""
    return min(detected, _ceiling(name) or detected)


def host_threads():
    """Respect process CPU affinity where the operating system exposes it."""
    return host_limits.slots()


def host_memory_mib():
    """Use physical memory bounded by the current cgroup, where applicable."""
    return host_limits.memory()[0]


def pilot_resources():
    """Read the opt-in resource plan used by offline analysis stages."""
    if os.environ.get("VOICE_RESOURCE_PROFILE") != "throughput":
        return None
    return MediaResources(resource_override("VOICE_CPU_BUDGET", host_threads()),
                          resource_override("VOICE_MEMORY_MIB", max(1, host_memory_mib())))


def speech_resources():
    """
    Apply an explicit CPU ceiling to concurrent speech work in either profile.

    Returns:
        The per-job resources, or None to preserve the ordinary automatic scheduler.
    """
    resources = pilot_resources()
    if resources is not None or _ceiling("VOICE_CPU_BUDGET") is None:
        return resources
    return MediaResources(resource_override("VOICE_CPU_BUDGET", host_threads()), host_memory_mib())


@dataclass(frozen=True)
class WhisperThreads:
    """Hold caller and provider ceilings separately from an automatic four-thread preset."""

    requested: int | None
    configured: int | None
    capacity: int

    @property
    def automatic(self):
        """Only an unconfigured default may be replaced by a measured width."""
        return self.requested is None and self.configured is None

    @property
    def count(self):
        """Use the smallest explicit ceiling, with four threads as the automatic preset."""
        if self.automatic:
            return min(4, self.capacity)
        return min(self.requested or self.capacity, self.configured or self.capacity, self.capacity)


def whisper_threads(requested, configured=None):
    """
    Capture the effective CPU budget once for a decoder and its fallbacks.

    Args:
        requested: Positive caller ceiling or None for automatic selection.
        configured: Optional maximum from the captured Whisper provider.

    Returns:
        Separate ceilings and the number of process-visible CPU slots.

    Raises:
        ValueError: An explicit caller limit is not a positive integer.
    """
    if requested is not None and (type(requested) is not int or requested < 1):
        raise ValueError("Число потоков Whisper должно быть положительным целым числом.")
    resources = pilot_resources()
    capacity = resources.threads if resources else resource_override("VOICE_CPU_BUDGET", host_threads())
    return WhisperThreads(requested, configured, capacity)


def stage_threads(default):
    """Use the stage preset within a configured pilot CPU allowance."""
    resources = pilot_resources()
    return min(default, resources.threads) if resources is not None else default


@contextmanager
def batch_slot(*, deadline=None):
    """Share a batch slot across Studio and MCP when both opt into the pilot."""
    deadline = min(monotonic() + 120, deadline) if deadline is not None else monotonic() + 120
    if fcntl is None:
        if not LOCAL_SLOT.acquire(timeout=max(0, deadline - monotonic())):
            raise ValueError("Анализ медиа занят другой задачей.")
        try:
            yield
        finally:
            LOCAL_SLOT.release()
        return
    ensure_temporary_root()
    SLOT.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with SLOT.open("a") as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if monotonic() >= deadline:
                    raise ValueError("Анализ медиа занят другой задачей.") from None
                sleep(min(.1, max(0, deadline - monotonic())))
        yield


def batch_media_job(operation):
    """Keep one heavy pilot batch active while allowing nested stages in that job."""
    @wraps(operation)
    def run(*args, **kwargs):
        """Reuse the same allocation for nested stage entry points."""
        if IN_BATCH.get() or pilot_resources() is None or kwargs.get("allow_empty") is True:
            return operation(*args, **kwargs)
        with batch_slot():
            token = IN_BATCH.set(True)
            try:
                return operation(*args, **kwargs)
            finally:
                IN_BATCH.reset(token)
    return run


@batch_media_job
def run_batch_stage(operation, *args, allow_empty=False, **kwargs):
    """Guard one heavy stage rather than holding the shared slot through unrelated enrichment.

    Small live-capture calls retain the existing allow_empty bypass. Nested stages reuse
    the same resource allocation; native operations keep their existing CPU/model options.
    """
    return operation(*args, **kwargs)


def run_bounded_batch_stage(operation, *args, deadline, **kwargs):
    """Admit native work within the caller's monotonic wall-clock budget.

    The operation must enforce the remaining budget itself after admission. UI OCR
    uses its independent lane; heavy audio/video stages share this pilot slot.
    """
    if monotonic() >= deadline:
        raise TimeoutError('Истёк бюджет проверки диалога.')
    if IN_BATCH.get() or pilot_resources() is None:
        return operation(*args, **kwargs)
    with batch_slot(deadline=deadline):
        if monotonic() >= deadline:
            raise TimeoutError('Истёк бюджет проверки диалога.')
        token = IN_BATCH.set(True)
        try:
            return operation(*args, **kwargs)
        finally:
            IN_BATCH.reset(token)
