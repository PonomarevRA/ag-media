"""Simulate paired GPU costs without depending on a particular device or clock."""
import unittest

from voice_studio.vision.nano_timing import NanoTiming


def step(timer, count=3, partial=700, full=1000):
    """Return the decision after reporting exactly the executions it requested."""
    mode = timer.plan(count)
    if mode in ("partial", "probe"):
        timer.record(count, "partial", partial)
    if mode in ("full", "probe"):
        timer.record(count, "full", full)
    return mode


class NanoTimingTests(unittest.TestCase):
    """Keep adaptation safe and bounded during changes of workload and device contention."""

    def test_probe_and_decide_per_count(self):
        """A profitable small batch cannot authorize a slow larger batch or a new stream."""
        timer = NanoTiming()
        for _ in range(2):
            self.assertEqual(step(timer, 1), "probe")
            self.assertEqual(step(timer, 15, partial=980), "probe")
        self.assertEqual(step(timer, 1), "partial")
        self.assertEqual(step(timer, 15, partial=980), "full")
        self.assertEqual(step(timer, 16), "full")
        self.assertEqual(step(NanoTiming(), 1), "probe")

    def test_one_favorable_probe_is_insufficient(self):
        """One anomalously fast partial run must not mask a later regression."""
        timer = NanoTiming()
        self.assertEqual(step(timer, partial=100), "probe")
        self.assertEqual(step(timer, partial=1050), "probe")
        for _ in range(29):
            self.assertEqual(step(timer), "full")

    def test_probe_budget_and_telemetry(self):
        """After startup the unused path costs only one extra invocation per 32 frames."""
        timer = NanoTiming()
        for _ in range(96):
            step(timer)
        self.assertEqual(timer.stats(), {
            "timing_probe": 5, "timing_partial": 91, "timing_full": 0,
            "timing_partial_runs": 96, "timing_full_runs": 5,
            "timing_partial_ns": 96 * 700, "timing_full_ns": 5000,
        })
        timer.stats().clear()
        self.assertEqual(timer.stats()["timing_probe"], 5)

    def test_drift_and_recovery(self):
        """Ignore a lone GPU stall, revert on sustained slowdown, resample the losing path."""
        timer = NanoTiming()
        for _ in range(4):
            step(timer)
        self.assertEqual(step(timer, partial=20000), "partial")
        self.assertEqual(step(timer, partial=920), "partial")
        self.assertEqual(step(timer, partial=1300), "partial")
        self.assertEqual(step(timer, partial=1300), "full")
        for _ in range(64):
            step(timer)
        self.assertEqual(step(timer), "partial")

    def test_invalid_or_missing_timings(self):
        """Invalid measurements cannot authorize an unmeasured partial path."""
        timer = NanoTiming()
        for count in (-1, 0, True, 2.5, 17):
            with self.assertRaises(ValueError):
                timer.plan(count)
        self.assertEqual(timer.plan(1), "probe")
        for mode, elapsed in [("full", 0), ("partial", -1), ("probe", 1), ("full", float("nan"))]:
            with self.assertRaises(ValueError):
                timer.record(1, mode, elapsed)
        self.assertEqual(step(timer, 1), "probe")
        self.assertEqual(step(timer, 1), "full")
