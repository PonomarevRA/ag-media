"""Qualify local end-to-end measurements independently of any inference library."""
from dataclasses import dataclass
from statistics import median


@dataclass(frozen=True)
class DeviceRun:
    """One full call with its input identity, stable evidence and observed execution path."""

    signature: str
    case: str
    device: str
    observed: bool
    quality: str
    elapsed_us: int
    peak_mib: int

    def __post_init__(self):
        """Reject empty evidence and telemetry that could make a missing run win."""
        if self.device not in ("cpu", "gpu", "npu") or type(self.observed) is not bool:
            raise ValueError("unknown device or observation")
        if not all(isinstance(s, str) and s for s in (self.signature, self.case, self.quality)):
            raise ValueError("missing identity or evidence")
        if any(type(x) is not int or x <= 0 for x in (self.elapsed_us, self.peak_mib)):
            raise ValueError("invalid measurement")


def qualify(reference, trials, limit_mib, *, repeats=2):
    """Accept a device only when every matched case is correct and faster.

    A signature binds host, model, runtime and workload settings. A case identifies
    a fixture within that signature. Compare medians per case so a win on one large
    job cannot hide a regression on a short job. The caller must report actual
    execution, including transfers and synchronization, not a preferred device.
    """
    if type(limit_mib) is not int or limit_mib <= 0 or type(repeats) is not int or repeats < 1:
        raise ValueError("invalid calibration limits")
    if not reference or not trials:
        return False
    signature, device = reference[0].signature, trials[0].device
    baseline, candidate, checks = {}, {}, {}
    for row in reference:
        if row.signature != signature or row.device != "cpu" or not row.observed:
            return False
        if checks.setdefault(row.case, row.quality) != row.quality:
            return False
        baseline.setdefault(row.case, []).append(row.elapsed_us)
    for row in trials:
        if (row.signature != signature or row.device != device or not row.observed
                or row.peak_mib > limit_mib or row.quality != checks.get(row.case)):
            return False
        candidate.setdefault(row.case, []).append(row.elapsed_us)
    for case, control in baseline.items():
        values = candidate.get(case, [])
        if min(len(control), len(values)) < repeats or median(values) >= median(control):
            return False
    return True


def requirements(device, threads, mib):
    """Charge host work and shared memory even when a device runs the tensors."""
    if device not in ("cpu", "gpu", "npu"):
        raise ValueError("unknown device")
    if any(type(value) is not int or value < 1 for value in (threads, mib)):
        raise ValueError("invalid host costs")
    return [threads, mib, int(device == "gpu"), int(device == "npu")]


def fastest(reference, candidates, limit_mib, *, repeats=2):
    """Return a measured device, keeping CPU when evidence is absent or inconsistent.

    Compare the sum of per-case medians so extra samples of an easy case cannot
    bias the choice. CPU still requires normal admission by the memory manager.
    """
    winner = "cpu"
    best = None
    for device in ("gpu", "npu"):
        rows = [row for row in candidates if row.device == device]
        if not qualify(reference, rows, limit_mib, repeats=repeats):
            continue
        times = {}
        for row in rows:
            times.setdefault(row.case, []).append(row.elapsed_us)
        total = sum(median(group) for group in times.values())
        if best is None or total < best:
            winner, best = device, total
    return winner
