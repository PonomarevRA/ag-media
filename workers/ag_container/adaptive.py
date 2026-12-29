"""Bounded, process-local execution of versioned pure NumPy graph stages."""
from collections import deque
from statistics import median
from threading import Lock
from time import perf_counter_ns

from .tensor_store import TensorStore, tensor_key


def _label(text):
    """Bound cache metadata and restrict IDs to immutable, nonempty labels."""
    if type(text) is not str or not 1 <= len(text) <= 200:
        raise ValueError("Use a string of 1..200 characters")
    return text


class _Costs:
    """Keep a robust reference time and measure the actual price of caching."""

    def __init__(self):
        """One bounded measurement history per named stage."""
        self.calls = self.hits = self.bypass = self.disables = 0
        self.errors = self.compute = self.overhead = 0
        self.history = deque(maxlen=15)
        self.samples = self.window_hits = self.expense = self.remaining = 0
        self.pause = 32

    def record(self, elapsed, compute, hit, bypass, auto):
        """Back off repeated losses, then recheck the workload within 256 invocations."""
        self.calls += 1
        self.hits += hit
        self.bypass += bypass
        self.compute += compute
        self.overhead += elapsed - compute
        if not hit:
            self.history.append(compute)
        if not auto or bypass or self.remaining:
            return
        self.samples += 1
        self.window_hits += hit
        self.expense += elapsed - compute
        if self.samples >= 8:
            # The cold first call should not decide whether a cheap operation is reused.
            saved = self.window_hits * (median(self.history) if self.history else 0)
            if saved <= self.expense * 1.1:
                self.disables += 1
                self.remaining = self.pause
                self.pause = min(self.pause * 4, 256)
            else:
                self.pause = 32
            self.samples = self.window_hits = self.expense = 0

    def summary(self):
        """Report aggregate CPU-side wall costs; concurrent stages can overlap."""
        return dict(calls=self.calls, hits=self.hits, runs=self.calls-self.hits, errors=self.errors,
                    bypass=self.bypass, disables=self.disables, cooldown=self.remaining,
                    compute_ms=self.compute/1e6, overhead_ms=self.overhead/1e6,
                    total_ms=(self.compute+self.overhead)/1e6)


class AdaptiveGraph:
    """Share exact inputs and intermediates between explicitly registered graph branches.

    A stage and revision identify one deterministic mapping, including model, parameters,
    backend and precision. Keep inputs stable during run. Only the selected pure stages
    may be reused. Keep clocks, random sampling, tracking and mutable KV state outside.
    """

    def __init__(self, namespace, *, max_bytes=32 << 20, mode="auto"):
        """Create an isolated graph for one tenant and model/session lifetime."""
        if mode not in ("auto", "on", "off"):
            raise ValueError("Expected auto, on or off")
        self._mode = mode
        self._namespace = _label(namespace)
        self._store = TensorStore(max_bytes)
        self._lock = Lock()
        self._costs = {}
        self._generation = 0

    def _begin(self, name):
        """Reserve a probe or direct execution without serializing the model itself."""
        with self._lock:
            if name not in self._costs:
                if len(self._costs) >= 256:
                    raise ValueError("Use stable names for at most 256 stages")
                self._costs[name] = _Costs()
            cost = self._costs[name]
            bypass = self._mode == "off" or cost.remaining > 0
            if cost.remaining:
                cost.remaining -= 1
            return cost, bypass, self._generation

    def run(self, name, function, *inputs, revision="v1"):
        """Time lookup, execution and snapshot separately. Failures never publish results."""
        start = perf_counter_ns()
        _label(revision)
        cost, bypass, generation = self._begin(_label(name))
        compute = 0
        try:
            if not inputs:
                raise ValueError("Pass the actual input tensors")
            value = None
            if not bypass:
                key = (self._namespace, generation, name, revision, tensor_key(*inputs))
                value = self._store.get(key)
            hit = value is not None
            if not hit:
                before = perf_counter_ns()
                value = function(*inputs)
                compute = perf_counter_ns() - before
                if not bypass:
                    with self._lock:
                        if generation == self._generation and not cost.remaining:
                            self._store.put(key, value)
        except Exception:
            with self._lock:
                cost.errors += 1
            raise
        with self._lock:
            previous = cost.disables
            cost.record(perf_counter_ns()-start, compute, hit, bypass, self._mode == "auto")
            if cost.disables != previous and generation == self._generation:
                cleanup = perf_counter_ns()
                self._store.discard_prefix((self._namespace, generation, name))
                cost.overhead += perf_counter_ns()-cleanup
        return value

    def clear(self):
        """Invalidate cached outputs, even for workers finishing an earlier generation."""
        with self._lock:
            self._generation += 1
            self._store.clear()
            self._costs.clear()

    def stats(self):
        """Return a JSON-safe snapshot without input values, hashes or result tensors."""
        with self._lock:
            stages = {name: cost.summary() for name, cost in self._costs.items()}
            return dict(mode=self._mode, cache=self._store.stats(), stages=stages)


class AdaptiveStream:
    """Gate a single, ordered stateless model by exact changes and measured cost.

    Bind the function and its settings for one stream. A positive max_fraction explicitly
    opts into approximate reuse. Returned arrays may be changed by the caller.
    """

    def __init__(self, function, *, max_bytes=8 << 20, max_gap=8, tile=32, axes=(0, 1),
                 max_fraction=0.0, halo=0, mode="auto"):
        """Bound the previous output separately from the one reference input frame."""
        from .adaptive_regions import Cadence
        if mode not in ("on", "off", "auto"):
            raise ValueError("Expected auto, on or off")
        self._function = function
        self._mode = mode
        self._store = TensorStore(max_bytes)
        self._policy = Cadence(max_gap, tile, max_fraction, axes=axes, halo=halo)
        self._cost = _Costs()
        self.last_decision = None

    def reset(self):
        """Invalidate previous state on a scene boundary without losing timing history."""
        self._store.clear()
        self._policy.reset()
        self.last_decision = None

    def run(self, frame, *, force=False):
        """Never carry forward predictions after a failure or across a bypass window."""
        start = perf_counter_ns()
        cost = self._cost
        bypass = self._mode == "off" or cost.remaining > 0
        if cost.remaining:
            cost.remaining -= 1
        compute = 0
        output = None
        self.last_decision = None
        try:
            if not bypass:
                self.last_decision = self._policy.decide(frame, force=force)
                if not self.last_decision.run:
                    output = self._store.get("last")
            hit = output is not None
            if not hit:
                before = perf_counter_ns()
                output = self._function(frame)
                compute = perf_counter_ns() - before
                if not bypass and not self._store.put("last", output):
                    self.reset()
        except Exception:
            self.reset()
            cost.errors += 1
            raise
        previous = cost.disables
        cost.record(perf_counter_ns()-start, compute, hit, bypass, self._mode == "auto")
        if cost.disables != previous:
            cleanup = perf_counter_ns()
            self.reset()
            cost.overhead += perf_counter_ns()-cleanup
        return output

    def stats(self):
        """Count actual executions, reused frames and direct bypasses separately."""
        return dict(mode=self._mode, cache=self._store.stats(), **self._cost.summary())
