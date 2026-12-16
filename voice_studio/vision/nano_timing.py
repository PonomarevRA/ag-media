"""Choose the NanoDet prefix from observed device costs for one ordered stream."""
from collections import defaultdict, deque
from statistics import median


def _validate_count(count):
    """Exact repeats bypass the scheduler. Work is rounded up to sixteenths of the full grid."""
    if type(count) is not int or not 1 <= count <= 16:
        raise ValueError("Expected a work bucket from 1 to 16")


class _Costs:
    """Keep independent histories because GPU occupancy can change at each batch size."""

    def __init__(self):
        """Retain three completed timings per path so one isolated stall cannot dominate."""
        self.times = {"full": deque(maxlen=3), "partial": deque(maxlen=3)}
        self.visits = 0
        self.use_partial = False

    def choose(self):
        """Probe twice at startup, then once every 32 uses to revisit the idle path."""
        self.visits += 1
        if self.visits <= 2 or self.visits % 32 == 0:
            return "probe"
        full, partial = self.times["full"], self.times["partial"]
        if min(len(full), len(partial)) < 2:
            return "full"
        # Until each median can reject an outlier, favor the full pass.
        # A narrower exit margin avoids switching on small timing changes.
        baseline = min(full) if len(full) == 2 else median(full)
        candidate = max(partial) if len(partial) == 2 else median(partial)
        limit = 96 if self.use_partial else 90
        self.use_partial = candidate * 100 <= baseline * limit
        return "partial" if self.use_partial else "full"


class NanoTiming:
    """Plan one batch at a time. Quality validation and fallback belong to the encoder."""

    def __init__(self):
        """Scope measurements to this device and stream, independently of shot resets."""
        self._costs = defaultdict(_Costs)
        self._stats = dict.fromkeys((
            "timing_full", "timing_partial", "timing_probe",
            "timing_full_runs", "timing_partial_runs", "timing_full_ns", "timing_partial_ns",
        ), 0)

    def plan(self, count):
        """Return full, partial or probe. A probe runs partial before full on the same input."""
        _validate_count(count)
        mode = "full" if count == 16 else self._costs[count].choose()
        self._stats["timing_" + mode] += 1
        return mode

    def record(self, count, mode, elapsed_ns):
        """Record a completed path including host copies and GPU wait, once per probe leg."""
        _validate_count(count)
        if mode not in ("full", "partial") or (count == 16 and mode != "full"):
            raise ValueError("Expected a completed NanoDet path")
        if type(elapsed_ns) is not int or elapsed_ns <= 0:
            raise ValueError("Expected a positive integer duration in nanoseconds")
        if count < 16:
            self._costs[count].times[mode].append(elapsed_ns)
        self._stats[f"timing_{mode}_runs"] += 1
        self._stats[f"timing_{mode}_ns"] += elapsed_ns

    def stats(self):
        """Separate decision counts from physical runs, including both sides of each probe."""
        return self._stats.copy()
