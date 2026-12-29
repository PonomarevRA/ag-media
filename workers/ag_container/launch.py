"""Choose an execution route for one selected model. No I/O, execution or model substitution."""
from dataclasses import KW_ONLY, dataclass
from math import isfinite
from statistics import median
from typing import Iterable


def _mib(value: int, field: str) -> None:
    """Validate integer resource limits; zero means no remaining allowance."""
    if type(value) is not int or value < 0:
        raise ValueError(f"{field} must be a nonnegative integer")


def _label(value: str) -> None:
    """IDs are opaque to the planner and never interpreted as paths or commands."""
    if type(value) is not str or not value.strip():
        raise ValueError("Expected a nonempty model or route ID")


@dataclass(frozen=True)
class Candidate:
    """A route supplied by an adapter that has already checked format and device support.

    weights_mib is the peak live weight set, including retained weights, not file size.
    resident_mib is its subset already charged to the sampled physical memory.
    overhead_mib covers additional runtime, scratch and cache reservations.
    Timings must describe this model, device, workload and cold/warm state.
    """
    name: str
    model: str
    weights_mib: int
    overhead_mib: int
    _: KW_ONLY
    eligible: bool = True
    resident_mib: int = 0
    timings_ms: tuple[float, ...] = ()
    verified: bool = False
    priority: int = 0

    def __post_init__(self) -> None:
        """Reject impossible reservations and non-finite measurements before comparing."""
        _label(self.name)
        _label(self.model)
        _mib(self.weights_mib, "weights_mib")
        _mib(self.overhead_mib, "overhead_mib")
        _mib(self.resident_mib, "resident_mib")
        if self.resident_mib > self.weights_mib:
            raise ValueError("Resident weights exceed the live set")
        if type(self.priority) is not int:
            raise ValueError("Expected integer priority")
        if type(self.eligible) is not bool or type(self.verified) is not bool:
            raise ValueError("Expected boolean eligibility and verification flags")
        if type(self.timings_ms) not in (tuple, list):
            raise ValueError("Expected timing samples")
        samples = tuple(self.timings_ms)
        for ms in samples:
            if type(ms) not in (float, int) or not 0 < ms <= 1e15 or not isfinite(ms):
                raise ValueError("Expected finite positive timings in milliseconds")
        object.__setattr__(self, "timings_ms", samples)

    @property
    def additional_mib(self) -> int:
        """Do not subtract the same live weights twice from current free RAM."""
        return self.weights_mib - self.resident_mib + self.overhead_mib

    @property
    def estimate(self) -> float | None:
        """Never promote a single run or an unverified result as a measured winner."""
        if not self.verified or len(self.timings_ms) < 2:
            return None
        return float(median(self.timings_ms))


@dataclass(frozen=True)
class Decision:
    """A transient recommendation. Resource owners still acquire a lease before launch.

    No request content is retained. With no choice, the adapter must not start a worker.
    For a memory refusal required_mib is the smallest additional footprint still eligible.
    """
    choice: str | None
    reason: str
    required_mib: int
    estimated_ms: float | None


def _preference(option: Candidate) -> tuple[int, int, str]:
    """The adapter defines cold-start policy. Ties prefer less new RAM then a stable ID."""
    return option.priority, option.additional_mib, option.name


def _winner(options: list[Candidate]) -> Decision:
    """Use verified medians only when the normal route has a comparable control."""
    default = min(options, key=_preference)
    control = default.estimate
    fastest = default
    best = control
    if control is not None:
        for candidate in sorted(options, key=_preference):
            estimate = candidate.estimate
            if estimate is not None and estimate < best:
                fastest, best = candidate, estimate
        if fastest is not default and best <= control * 0.97:
            return Decision(fastest.name, "measured", fastest.additional_mib, best)
    return Decision(default.name, "preferred", default.additional_mib, control)


def select(model: str, candidates: Iterable[Candidate], *, available_mib: int,
           weight_limit_mib: int | None = None, required: str | None = None) -> Decision:
    """Filter by exact model, user request, compatibility and both memory budgets.

    available_mib is headroom after other pending reservations. weight_limit_mib
    caps the complete weight set of this job, including any already resident part.
    required pins a route and never authorizes fallback to another one.
    """
    _label(model)
    _mib(available_mib, "available_mib")
    if weight_limit_mib is not None:
        _mib(weight_limit_mib, "weight_limit_mib")
    if required is not None:
        _label(required)
    names = set()
    compatible = []
    for candidate in candidates:
        if not isinstance(candidate, Candidate):
            raise ValueError("Expected Candidate instances")
        if candidate.model != model or (required is not None and candidate.name != required):
            continue
        if candidate.name in names:
            raise ValueError("Duplicate route for selected model")
        names.add(candidate.name)
        if candidate.eligible:
            compatible.append(candidate)
    if not compatible:
        return Decision(None, "unavailable", 0, None)
    allowed = [c for c in compatible if weight_limit_mib is None or c.weights_mib <= weight_limit_mib]
    if not allowed:
        return Decision(None, "weight_limit", min(c.additional_mib for c in compatible), None)
    fitting = [c for c in allowed if c.additional_mib <= available_mib]
    if not fitting:
        return Decision(None, "memory", min(c.additional_mib for c in allowed), None)
    if required is not None:
        chosen = fitting[0]
        return Decision(chosen.name, "required", chosen.additional_mib, chosen.estimate)
    return _winner(fitting)
