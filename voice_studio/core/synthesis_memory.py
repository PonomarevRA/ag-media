"""Track local weight ceilings and share worker charges across Studio and SDK processes."""
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
from threading import Condition, Event, Thread
from time import monotonic

from voice_studio import inference_pilot
from voice_studio.core import memory_budget, synthesis_launch, weight_plan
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
    shared: memory_budget.Lease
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
        """
        Read headroom for a new worker without changing the pool or evicting a slot.

        Args:
            total: Host or container capacity in MiB.
            free: Current reclaimable memory in MiB.
            key: Checkpoint identity for the observed overhead.
            adaptive: Whether this worker uses previous RSS measurements.
            reserve_floor: Additional runtime minimum in MiB from a measured profile.

        Returns:
            The effective free memory, remaining weight ceiling and runtime reserve.
        """
        weights = sum(slot.amount for slot in self.active)
        baseline = self.initial_free if self.active else free
        pending = baseline - sum(slot.charge for slot in self.active)
        reserve = max(weight_plan.runtime_reserve_mib(), reserve_floor)
        if adaptive:
            reserve = max(reserve, self.overhead.get(key, 0))
        limit = max(0, weight_plan.weight_limit_mib(total) - weights)
        # Both ledgers include our local workers. Intersect their remaining allowances.
        available = max(0, min(free, pending, memory_budget.available_mib()))
        return synthesis_launch.Capacity(available, limit, reserve)

    def _claim(self, key, adaptive, model, sdk, layout, capacity):
        """Reserve before selecting a mode. Roll back every uncommitted grant."""
        shared = None
        try:
            if capacity.budget >= layout.minimum:
                # Another launch may have taken capacity since our forecast.
                shared = memory_budget.reserve(capacity.required_mib(layout),
                                               minimum_mib=layout.minimum + capacity.reserve)
                capacity = synthesis_launch.Capacity(shared.mib, capacity.limit, capacity.reserve)
            if sdk:
                decision = synthesis_launch.loading(sdk, model, layout, capacity)
                inference_pilot.event("synthesis_launch", model=model, mode=decision.choice or "blocked",
                                      reason=decision.reason, required_mib=decision.required_mib,
                                      available_mib=capacity.available, budget_mib=capacity.budget,
                                      reserve_mib=capacity.reserve)
                if decision.choice is None:
                    return None
            if shared is None:
                return None
            slot = _Slot(key, capacity.budget, capacity.reserve, adaptive, shared)
            self.active.add(slot)
            shared = None  # The local slot now owns the interprocess reservation.
            return slot
        finally:
            if shared is not None:
                shared.release()

    def acquire(self, key, layout, deadline, adaptive, *, model=None, sdk=None, reserve_floor=0):
        """Admit a staged or full worker. Idle eviction must run outside the pool lock."""
        while True:
            with self.changed:
                _remaining(deadline)
                total, free = weight_plan.memory_sample()
                if not self.active:
                    self.initial_free = free
                capacity = self.capacity(total, free, key, adaptive, reserve_floor)
                slot = self._claim(key, adaptive, model, sdk, layout, capacity)
                if slot is not None:
                    return slot
                if not self.active or min(weight_plan.weight_limit_mib(total), total - capacity.reserve) < layout.minimum:
                    if layout.minimum == layout.full:
                        raise ValueError(f"Для загрузки весов нужно {layout.full} МиБ, доступно {capacity.budget} МиБ.")
                    raise weight_plan.insufficient_memory(layout.minimum, capacity.budget)
                candidates = [s for s in self.active if s.evict_idle is not None]
                if not candidates:
                    # Only local releases signal this condition. If memory is the
                    # bottleneck, also notice other processes exiting or yielding.
                    delay = _remaining(deadline)
                    if capacity.limit >= layout.minimum:
                        delay = min(delay, .5)
                    self.changed.wait(delay)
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
            slot.shared.observe_peak(rss)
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
            slot.shared.release()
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
    """
    Preview a cold launch without claiming memory or evicting a live worker.

    Args:
        model: Builtin synthesis model ID.
        path: Checkpoint file used for optional RSS history.
        layout: Weight sizes for a supported model, or None for a legacy estimate.

    Returns:
        Current weight allowance in MiB and live planning details. A missing
        shared ledger reading blocks the forecast until it can be checked again.
    """
    sdk = synthesis_launch.planner()
    if layout is None:
        return weight_plan.budget_mib(), {}
    key, adaptive = _tracking(model, path, os.environ, sdk is not None)
    try:
        with _POOL.changed:
            capacity = _POOL.capacity(*weight_plan.memory_sample(), key, adaptive)
    except memory_budget.MemoryBudgetError:
        return 0, dict(budgetSource="live", reason="budget_unavailable")
    required, reason = synthesis_launch.forecast(sdk, model, layout, capacity)
    details = dict(budgetSource="live", availableMiB=capacity.available, reserveMiB=capacity.reserve,
                   weightLimitMiB=capacity.limit, requiredMiB=required, reason=reason)
    return capacity.budget, details


def can_reuse(model, slot, charge):
    """
    Check the working buffers of an existing renderer without reserving its weights twice.

    Args:
        model: Builtin synthesis model ID.
        slot: Live worker reservation, or None for an unmanaged renderer.
        charge: Retention allowance in MiB, zero for manual retention.

    Returns:
        Whether the current request may use this worker under the live limits.
    """
    sdk = synthesis_launch.planner()
    if slot is None:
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
        # The shared ledger has already charged this slot's runtime floor.
        shared = memory_budget.available_mib() + slot.charge - slot.amount
        available = max(0, min(free, pending, shared))
        if not sdk:
            return slot.amount <= limit and reserve <= available
        route = sdk.Candidate("warm", model, slot.amount, reserve, resident_mib=slot.amount)
        decision = sdk.select(model, [route], available_mib=available, weight_limit_mib=max(0, limit))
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
        return min(free, memory_budget.available_mib()) < weight_plan.runtime_reserve_mib()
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
def worker_slot(model, path, env, timeout, *, layout=None, measured=None, fallback_path=None):
    """Reserve weights and runtime for one process, including any warm idle time.

    Measured working buffers apply equally to resident and one-shot attempts.
    Full-only adapters can supply a verified layout and its primary file for RSS tracking.
    Unstaged native engines retain their own loading policy under an estimated lease.
    The parent's weight ceiling still applies. RSS feedback informs future admission.
    """
    deadline = monotonic() + timeout
    if layout is None and path and Path(path).is_file():
        layout = weight_plan.calibrate(model, path, budget=0)
    if layout is None:
        if model in {"coqui", "f5", "omnivoice"}:
            from voice_studio.core.inference_memory import weight_mib

            # A legacy engine loads all weights, even if the checkpoint has no layout.
            estimate = max(1024, weight_mib(fallback_path or path)) + weight_plan.runtime_reserve_mib()
            with memory_budget.reserve(estimate):
                yield env, _remaining(deadline)
            return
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
