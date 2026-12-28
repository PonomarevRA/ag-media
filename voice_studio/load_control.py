"""Bound optional concurrency using a rolling, per-request resource calibration."""
from collections import deque
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Load:
    """Current cap on parallel jobs, with the telemetry used to select it."""

    slots: int
    reason: str
    sustained: bool
    rss_mib: int | None
    thermal: str


class LoadControl:
    """Observe a request in monotonic time. The owner serializes updates.

    Drop concurrency immediately near the RSS ceiling or at serious heat.
    A sustained fair reading is also actionable. Recovery requires an unbroken
    period below both pressure bands. Existing work is never preempted.
    """

    def __init__(self, target_mib):
        """Use a positive process-tree target, independent of hard allocation limits."""
        if type(target_mib) is not int or target_mib < 1:
            raise ValueError("invalid RSS target")
        self.target = target_mib
        self.start = self.last = self.fair = self.cool = None
        self.slots = 3
        self.peak = self.samples = 0
        self.warm_peak = self.warm_samples = self.limited = 0
        self.recent_growth = deque(maxlen=8)
        self.previous_rss = None
        self.reserve = 0
        self.cooling_required = False

    def observe(self, now, rss_mib, thermal):
        """Consume one sample in seconds and MiB. Never promote on missing RSS."""
        if not isfinite(now) or (self.last is not None and now < self.last):
            raise ValueError("clock must be monotonic")
        if self.start is None:
            self.start = now
        if self.last is not None and now - self.last > 6:
            self.fair = self.cool = None
            self.recent_growth.clear()
            self.previous_rss = None
        self.last = now
        sustained = now - self.start >= 30
        if thermal not in ("nominal", "fair", "serious", "critical"):
            thermal = "unknown"
        if thermal != "fair":
            self.fair = None
        elif self.fair is None:
            self.fair = now
        if type(rss_mib) is not int or rss_mib <= 0:
            rss_mib = None
        self._calibrate(rss_mib, sustained)
        warm = self.fair is not None and now - self.fair >= 20
        if warm or thermal in ("serious", "critical"):
            # After thermal throttling every recovery step needs confirmed cooling.
            # A host without a sensor can still recover from memory pressure alone.
            self.cooling_required = True
        self.samples += 1
        self.peak = max(self.peak, rss_mib or 0)
        if sustained:
            self.warm_samples += 1
            self.warm_peak = max(self.warm_peak, rss_mib or 0)
        limit, reason = self._pressure(rss_mib, thermal, warm)
        awaiting_cooling = self.cooling_required and thermal != "nominal"
        if limit <= self.slots:
            self.cool = None
            self.slots = limit
        elif awaiting_cooling or thermal == "fair" or rss_mib * 100 >= 75 * self.target:
            self.cool = None
            reason = "hold"
        elif self.cool is None or now - self.cool < 10:
            if self.cool is None:
                self.cool = now
            reason = "cooldown"
        else:
            self.slots += 1
            if self.slots == 3:
                self.cooling_required = False
            self.cool = now
            reason = "recover"
        self.limited += int(self.slots < 3)
        return Load(self.slots, reason, sustained, rss_mib, thermal)

    def _calibrate(self, rss, sustained):
        """Reserve observed short-term growth after warmup, without keeping a startup spike forever."""
        if rss is not None and self.previous_rss is not None:
            self.recent_growth.append(max(0, rss - self.previous_rss))
        self.previous_rss = rss
        self.reserve = 0
        if sustained and len(self.recent_growth) == self.recent_growth.maxlen:
            # Ignore one isolated surge. Bound the guard by one tenth of the budget.
            self.reserve = min(self.target // 10, sorted(self.recent_growth)[-2])

    def _pressure(self, rss, thermal, warm):
        """Keep the native fallback alive even when additional work is unsafe."""
        if thermal in ("serious", "critical"):
            return 1, "thermal"
        if rss is None:
            return 1, "missing-rss"
        if rss * 100 >= self.target * 95:
            return 1, "rss-high"
        if rss * 100 >= self.target * 85:
            return 2, "rss-rising"
        if (rss + self.reserve) * 100 >= self.target * 85:
            return 2, "observed-growth"
        if warm:
            return 2, "sustained-heat"
        return 3, "headroom"
