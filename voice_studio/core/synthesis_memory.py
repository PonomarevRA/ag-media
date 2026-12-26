"""Account for weight plans and measured CPU worker memory in one Studio process."""
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
from threading import Condition, Event, Thread
from time import monotonic

from voice_studio import inference_pilot
from voice_studio.core import synthesis_launch, weight_plan
from voice_studio.core.worker_rss import resident_mib
from voice_studio.core.media_resources import host_threads, resource_override


def _remaining(deadline):
    """Charge queue time to the caller's original monotonic timeout."""
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise ValueError("Истекло время ожидания памяти для синтеза.")
    return remaining


@dataclass(eq=False)
class _Slot:
    """MiB reservation and observed peak for one process, never any prompt or speaker data."""
    key: tuple
    amount: int
    reserve: int
    adaptive: bool
    peak: int = 0
    evict_idle: object = None

    @property
    def charge(self):
        """Keep the launch floor until release even if the process temporarily shrinks."""
        return max(self.amount + self.reserve, self.peak)


class _Environment(dict):
    """Keep the lease on the parent side only. Popen exports just the string entries."""
    slot: _Slot


class _WorkerPool:
    """Track outstanding launches, live peaks and idle workers under one condition."""

    def __init__(self):
        """Start empty and learn only from this Studio session."""
        self.changed = Condition()
        self.initial_free = 0
        self.active = set()
        self.overhead = OrderedDict()

    def capacity(self, total, free, key, adaptive, reserve_floor=0):
        """Bound both free-memory snapshots. Never subtract an observed RSS twice."""
        if not self.active:
            self.initial_free = free
        weights = sum(slot.amount for slot in self.active)
        pending = self.initial_free - sum(slot.charge for slot in self.active)
        reserve = max(weight_plan.runtime_reserve_mib(), reserve_floor)
        if adaptive:
            reserve = max(reserve, self.overhead.get(key, 0))
        limit = max(0, weight_plan.weight_limit_mib(total) - weights)
        return synthesis_launch.Capacity(max(0, min(free, pending)), limit, reserve)

    def acquire(self, key, layout, deadline, adaptive, *, model=None, sdk=None, reserve_floor=0):
        """Admit a staged or full worker. Idle eviction must run outside the pool lock."""
        while True:
            with self.changed:
                _remaining(deadline)
                total, free = weight_plan.memory_sample()
                capacity = self.capacity(total, free, key, adaptive, reserve_floor)
                allowed = capacity.budget >= layout.minimum
                if sdk:
                    decision = synthesis_launch.loading(sdk, model, layout, capacity)
                    allowed = decision.choice is not None
                    inference_pilot.event("synthesis_launch", model=model, mode=decision.choice or "blocked",
                                          reason=decision.reason, required_mib=decision.required_mib,
                                          available_mib=capacity.available, budget_mib=capacity.budget,
                                          reserve_mib=capacity.reserve)
                if allowed:
                    slot = _Slot(key, min(layout.full, capacity.budget), capacity.reserve, adaptive)
                    self.active.add(slot)
                    return slot
                if not self.active or min(weight_plan.weight_limit_mib(total), total - capacity.reserve) < layout.minimum:
                    if layout.minimum == layout.full:
                        raise ValueError(f"Для загрузки весов нужно {layout.full} МиБ, доступно {capacity.budget} МиБ.")
                    raise weight_plan.insufficient_memory(layout.minimum, capacity.budget)
                candidates = [s for s in self.active if s.evict_idle is not None]
                if not candidates:
                    self.changed.wait(_remaining(deadline))
                    continue

            # An eviction callback takes the resident service's own lock and rechecks idleness.
            # Avoid the inverse lock order with its shutdown and slot release paths.
            for candidate in candidates:
                evict = candidate.evict_idle
                if evict is not None and evict():
                    break
            else:
                with self.changed:
                    self.changed.wait(min(0.25, _remaining(deadline)))

    def sample(self, slot, rss):
        """Remember only a bounded numerical estimate per checkpoint, including startup peaks."""
        if rss is None or rss <= slot.peak:
            return
        with self.changed:
            if slot not in self.active:
                return
            slot.peak = rss
            extra = max(0, rss - slot.amount)
            self.overhead[slot.key] = max(extra, self.overhead.get(slot.key, 0))
            self.overhead.move_to_end(slot.key)
            if len(self.overhead) > 32:
                self.overhead.popitem(last=False)

    def release(self, slot):
        """Wake waiting callers on success, worker failure or timeout."""
        with self.changed:
            self.active.remove(slot)
            self.changed.notify_all()


_POOL = _WorkerPool()


def _tracking(model, path, env, automatic):
    """Learn a high-water mark only for the current asset and an enabled RSS sampler."""
    default = "1" if automatic else env.get("AG_MEDIA_RESIDENT_TTS")
    if env.get("AG_MEDIA_ADAPTIVE_MEMORY", default) != "1":
        return (), False
    info = Path(path).stat()
    return (model, info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns), True


def preview(model, path, layout):
    """Estimate a cold launch from live reservations. Never wait or evict during catalog reads."""
    sdk = synthesis_launch.planner()
    if not sdk:
        return weight_plan.budget_mib(), {}
    key, adaptive = _tracking(model, path, os.environ, True)
    with _POOL.changed:
        capacity = _POOL.capacity(*weight_plan.memory_sample(), key, adaptive)
    decision = synthesis_launch.loading(sdk, model, layout, capacity)
    details = dict(availableMiB=capacity.available, reserveMiB=capacity.reserve,
                   requiredMiB=decision.required_mib, reason=decision.reason)
    return capacity.budget, details


def can_reuse(model, slot, charge):
    """Charge only new working buffers against current free RAM for a live renderer."""
    sdk = synthesis_launch.planner()
    if not sdk or slot is None:
        return True
    with _POOL.changed:
        if slot not in _POOL.active or (charge and slot.charge > charge):
            return False
        total, free = weight_plan.memory_sample()
        others = _POOL.active - {slot}
        limit = weight_plan.weight_limit_mib(total) - sum(item.amount for item in others)
        pending = _POOL.initial_free - sum(item.charge for item in others) - slot.amount
        # A retention lease may be more conservative than the current RSS sample.
        # Only the weights are already resident. Keep the remaining cost for rendering.
        reserve = max(weight_plan.runtime_reserve_mib(), max(slot.charge, charge) - slot.amount)
        route = sdk.Candidate("warm", model, slot.amount, reserve, resident_mib=slot.amount)
        decision = sdk.select(model, [route], available_mib=max(0, min(free, pending)),
                              weight_limit_mib=max(0, limit))
    inference_pilot.event("synthesis_reuse", model=model, mode=decision.choice or "blocked",
                          reason=decision.reason, required_mib=decision.required_mib)
    return decision.choice is not None


def adaptive_worker(env):
    """Whether this launch has a supported plan and opted into RSS sampling."""
    return isinstance(env, _Environment) and env.slot.adaptive


def idle_pressure():
    """Return true when free memory no longer covers the runtime floor for a new worker."""
    try:
        _, free = weight_plan.memory_sample()
        return free < weight_plan.runtime_reserve_mib()
    except (OSError, ValueError):
        # On an unavailable system sample prefer releasing idle weights to guessing.
        return True


@contextmanager
def watch_worker(env, pid, evict_idle=None):
    """Observe an owned child for its lifetime, without blocking the IPC reader.

    The optional non-blocking callback may stop this exact idle worker. An unavailable
    RSS probe never reduces the static reservation. No PID is reused across launches.
    """
    if not isinstance(env, _Environment):
        yield
        return
    slot = env.slot
    done = Event()

    def monitor():
        """Stop sampling at context exit. Only the owner can kill a worker."""
        while not done.wait(0.2):
            _POOL.sample(slot, resident_mib(pid))

    thread = None
    with _POOL.changed:
        slot.evict_idle = evict_idle
        _POOL.changed.notify_all()
    try:
        if slot.adaptive:
            _POOL.sample(slot, resident_mib(pid))
            thread = Thread(target=monitor, name="speech-rss", daemon=True)
            thread.start()
        yield
    finally:
        done.set()
        if thread and thread.ident is not None:
            thread.join()
        with _POOL.changed:
            slot.evict_idle = None
            _POOL.changed.notify_all()


@contextmanager
def worker_slot(model, path, env, timeout, *, layout=None, measured=None):
    """Reserve weights and runtime for one process, including any warm idle time.

    Measured working buffers apply equally to resident and one-shot attempts.
    Full-only adapters can supply a verified layout and its primary file for RSS tracking.
    Unsupported checkpoints keep the original policy. An adaptive child still cannot
    exceed the parent weight ceiling. RSS feedback is admission control, not an OS cap.
    """
    deadline = monotonic() + timeout
    if layout is None and path and Path(path).is_file():
        layout = weight_plan.calibrate(model, path, budget=0)
    if layout is None:
        yield env, timeout
        return
    sdk = synthesis_launch.planner()
    key, adaptive = _tracking(model, path, env, sdk is not None)
    reserve_floor = measured.reserve_mib if measured else 0
    slot = _POOL.acquire(key, layout, deadline, adaptive, model=model, sdk=sdk, reserve_floor=reserve_floor)
    try:
        worker_env = _Environment(env, AG_MEDIA_WEIGHT_MIB=str(slot.amount))
        if sdk:
            worker_env["AG_MEDIA_RUNTIME_RESERVE_MIB"] = str(slot.reserve)
            if model == "f5":
                threads = resource_override("VOICE_CPU_BUDGET", host_threads())
                worker_env["OMP_NUM_THREADS"] = str(resource_override("OMP_NUM_THREADS", min(4, threads)))
        worker_env.slot = slot
        yield worker_env, _remaining(deadline)
    finally:
        _POOL.release(slot)
        if slot.adaptive:
            inference_pilot.event("worker_memory", model=model, weights_mib=slot.amount, reserve_mib=slot.reserve,
                                  sampled_peak_mib=slot.peak or None, charge_mib=slot.charge)
