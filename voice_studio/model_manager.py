"""Per-Studio resource budgets and bounded residency for native model workers."""
from contextlib import contextmanager
from dataclasses import dataclass
import os
from voice_studio.core import host_limits, memory_budget
import re
import subprocess
import sys
from threading import Lock, Timer
from time import monotonic

from voice_studio import inference_pilot as policy
from voice_studio.core.media_resources import host_memory_mib, host_threads, resource_override


@dataclass(frozen=True)
class Plan:
    """Process limits and workload choices at a stage boundary."""
    threads: int
    memory_mib: int
    resident_mib: int
    vision_batch: int
    overlap: bool
    gpu: bool


def available_mib(*, strict=False):
    """Return zero on missing telemetry for optional work, capacity for legacy callers."""
    try:
        if sys.platform == "darwin":
            raw = subprocess.check_output(["/usr/bin/vm_stat"], text=True, timeout=1)
            page = int(re.search(r"page size of (\d+)", raw)[1])
            counts = re.findall(r"^Pages (?:free|inactive):\s+(\d+)", raw, re.M)
            if len(counts) == 2:
                return sum(map(int, counts)) * page // (1024 * 1024)
        elif sys.platform in {"linux", "win32"}:
            return host_limits.memory()[1]
    except (OSError, ValueError, IndexError, TypeError, subprocess.SubprocessError):
        pass
    return 0 if strict else host_memory_mib()


@dataclass
class Entry:
    """A model's estimated retained cost and the time it became idle."""
    mib: int
    close: object
    users: int = 0
    idle_since: float = 0
    timer: object = None


class ModelManager:
    """Track model use. Retire only idle workers, outside the registry lock."""

    def __init__(self):
        """Start without live workers or background pressure polling."""
        self.lock = Lock()
        self.entries = {}
        self.closing = set()
        self.sample_time = -10
        self.available = 0
        self.gpu_slot = Lock()

    def plan(self):
        """Respect configured ceilings, sampling available memory at most once per second."""
        threads = resource_override("VOICE_CPU_BUDGET", host_threads())
        memory = resource_override("VOICE_MEMORY_MIB", host_memory_mib())
        if not policy.enabled():
            return Plan(threads, memory, 0, 1, False, False)
        with self.lock:
            if monotonic() - self.sample_time >= 1:
                try:
                    self.available = min(available_mib(strict=True), memory_budget.available_mib())
                except memory_budget.MemoryBudgetError:
                    # A missing shared forecast disables speculative work. Mandatory
                    # launches will report their own definitive admission result.
                    self.available = 0
                self.sample_time = monotonic()
            free = min(memory, self.available)
        overlap = threads >= 8 and free >= 6144 and os.getenv("VOICE_VIDEO_PARALLEL") != "0"
        batch = 4 if threads >= 12 and free >= 8192 else 2 if threads >= 6 and free >= 4096 else 1
        batch = resource_override("AG_MEDIA_VISION_BATCH", batch)
        if os.getenv("VOICE_VIDEO_PARALLEL") == "0":
            batch = 1
        resident = resource_override("AG_MEDIA_RESIDENT_MIB", min(memory // 4, max(0, free - 2048)))
        gpu = free >= 4096 and os.getenv("AG_MEDIA_PILOT_DEVICE", "auto") == "auto"
        if os.getenv("AG_MEDIA_SUSTAINED") == "1":
            from voice_studio.load_monitor import capacity
            allowed = capacity(3)
            if allowed < 3:
                batch = min(batch, allowed)
                overlap = overlap and allowed > 1
        return Plan(threads, memory, resident, batch, overlap, gpu)

    def face_workers(self, ceiling, *, preparing=False):
        """Re-evaluate CPU and reclaimable memory at each detector window boundary."""
        from voice_studio import flow_schedule
        if not flow_schedule.enabled():
            return ceiling
        return flow_schedule.face_workers(self.plan(), flow_schedule.current_lanes(), ceiling,
                                          preparing=preparing)

    def _remove(self, name):
        """Reserve an idle name until its native shutdown callback has returned."""
        entry = self.entries.pop(name)
        if entry.timer:
            entry.timer.cancel()
        self.closing.add(name)
        return name, entry.close

    def _release(self, victims):
        """Avoid holding the registry lock while waiting for a worker process."""
        for name, callback in victims:
            try:
                callback()
                policy.event("model_retired", model=name)
            except Exception as exc:
                policy.event("model_close_error", model=name, reason=type(exc).__name__)
            finally:
                with self.lock:
                    self.closing.discard(name)

    def retire_idle(self, name):
        """Release one inactive model before a predicted peak, respecting active leases."""
        with self.lock:
            entry = self.entries.get(name)
            if entry is None or entry.users:
                return False
            victim = self._remove(name)
        self._release([victim])
        return True

    def close_idle(self):
        """Release every unused worker without interrupting active requests."""
        with self.lock:
            victims = [self._remove(k) for k, v in list(self.entries.items()) if not v.users]
        self._release(victims)

    def _expire(self, name, entry, stamp):
        """Ignore obsolete timer callbacks after a new lease or reload."""
        with self.lock:
            if self.entries.get(name) is not entry or entry.users or entry.idle_since != stamp:
                return
            victim = self._remove(name)
        self._release([victim])

    def _admit(self, name, mib, close, limit):
        """Evict the least recently used idle models first, never an in-flight model."""
        victims = []
        with self.lock:
            used = sum(e.mib for e in self.entries.values())
            needed = 0 if name in self.entries else mib
            for key, entry in sorted(self.entries.items(), key=lambda item: item[1].idle_since):
                if used + needed <= limit:
                    break
                if not entry.users:
                    victims.append(self._remove(key))
                    used -= entry.mib
                    if key == name:
                        needed = mib
            allowed = name not in self.closing and used + needed <= limit
            if allowed:
                entry = self.entries.setdefault(name, Entry(mib, close))
                entry.users += 1
                if entry.timer:
                    entry.timer.cancel()
                    entry.timer = None
        self._release(victims)
        return allowed

    @contextmanager
    def lease(self, name, mib, close, *, until_exit=False):
        """Account for a managed model. An owner with its own idle timer releases on exit."""
        from voice_studio.hardware_schedule import detached_reserve
        limit = max(0, self.plan().resident_mib - detached_reserve())
        allowed = self._admit(name, mib, close, limit)
        try:
            yield allowed
        finally:
            if allowed:
                with self.lock:
                    entry = self.entries[name]
                    entry.users -= 1
                    if not entry.users and until_exit:
                        del self.entries[name]
                    elif not entry.users:
                        entry.idle_since = monotonic()
                        timer = Timer(policy.idle_seconds(), self._expire, (name, entry, entry.idle_since))
                        entry.timer = timer
                        timer.daemon = True
                        timer.start()


MANAGER = ModelManager()
