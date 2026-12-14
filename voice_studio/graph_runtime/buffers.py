"""Bound reusable NumPy storage across concurrent ONNX sessions in one process."""
from contextlib import contextmanager
from math import prod
from operator import index
from threading import Lock

import numpy as np


class TensorPool:
    """Lease disjoint C-contiguous arrays and evict oldest idle storage first."""

    def __init__(self, budget=64 * 1024**2):
        """Limit live plus retained array payloads, excluding runtime-private allocations."""
        self.budget = index(budget)
        if self.budget < 1:
            raise ValueError("Invalid byte budget")
        self.lock = Lock()
        self.idle = []
        self.bytes = self.active = self.peak = self.hits = self.misses = 0

    @contextmanager
    def lease(self, shape, dtype):
        """A borrower must finish reading before releasing this array, including on errors."""
        shape = tuple(map(index, shape))
        dtype = np.dtype(dtype)
        if dtype.kind not in "fiub" or not dtype.isnative or any(d <= 0 for d in shape):
            raise ValueError("Expected a dense numeric tensor")
        size = prod(shape) * dtype.itemsize
        with self.lock:
            if size > self.budget - self.active:
                raise MemoryError("Tensor pool exhausted")
            for i, item in enumerate(self.idle):
                if item.shape == shape and item.dtype == dtype:
                    array = self.idle.pop(i)
                    self.hits += 1
                    break
            else:
                while self.bytes + size > self.budget:
                    self.bytes -= self.idle.pop(0).nbytes
                array = np.empty(shape, dtype=dtype)
                self.bytes += size
                self.misses += 1
            self.active += size
            self.peak = max(self.peak, self.active)
        try:
            yield array
        finally:
            with self.lock:
                self.active -= size
                self.idle.append(array)

    def usage(self):
        """Snapshot payload counters without guessing GPU or process memory."""
        with self.lock:
            return dict(budget=self.budget, allocated=self.bytes, active=self.active,
                        peak=self.peak, hits=self.hits, misses=self.misses)


SHARED = TensorPool()
