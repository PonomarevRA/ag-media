"""Numerical gates for every output of every distinct held-out input."""
from hashlib import sha256
import numpy as np


def identity(row):
    """Fingerprint a feed in memory to reject leakage between calibration and validation."""
    digest = sha256()
    for name in sorted(row):
        value = row[name]
        if value.dtype.kind not in "fiub" or not value.size or not np.isfinite(value).all():
            raise ValueError("Expected finite numeric inputs")
        digest.update(repr((name, value.shape, value.dtype.str)).encode())
        digest.update(value.tobytes())
    return digest.digest()


def validate_inputs(calibration, held):
    """Require independent, varied examples so a repeated batch row cannot pass unnoticed."""
    train = {identity(row) for row in calibration}
    test = {identity(row) for row in held}
    if not train or len(test) < 2 or len(test) != len(held) or train & test:
        raise ValueError("Need distinct validation examples disjoint from calibration")


def compare(expected, actual):
    """Check all values, shapes and dtypes. Discrete outputs must match exactly."""
    if len(expected) != len(actual) or not expected:
        raise ValueError("Output count changed")
    peak, valid = 0.0, True
    for a, b in zip(expected, actual):
        if a.shape != b.shape or a.dtype != b.dtype or not a.size:
            raise ValueError("Output shape or type changed")
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("Non-finite model output")
        if a.dtype.kind == "f":
            peak = max(peak, float(np.max(np.abs(a.astype(np.float64) - b))))
            valid &= bool(np.allclose(b, a, rtol=1e-4, atol=1e-4))
        else:
            valid &= np.array_equal(a, b)
    return valid, peak


def evaluate(runner, held, reference, width, semantic=None):
    """Test each sample separately, repeating full batches with reversed item order."""
    tests = changes = numerical = 0
    peak = 0.0
    for start in range(0, len(held), width):
        indices = list(range(start, start+width))
        for order in ([indices, indices[::-1]] if width > 1 else [indices]):
            with runner.run([held[i] for i in order]) as outputs:
                for offset, index in enumerate(order):
                    if width == 1:
                        single = outputs
                    else:
                        if any(not x.ndim or x.shape[0] != width for x in outputs):
                            raise ValueError("Batch axis missing")
                        single = [x[offset:offset+1] for x in outputs]
                    ok, diff = compare(reference[index], single)
                    peak = max(peak, diff)
                    numerical += int(not ok)
                    if semantic:
                        changes += int(not semantic(index, single))
                    tests += 1
    return dict(ok=not (changes or numerical), comparisons=tests, max_abs=peak,
                numerical_failures=numerical, task_failures=changes if semantic else None)
