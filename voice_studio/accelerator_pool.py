"""Bound reusable PyTorch input tensors within one worker process.

Importing the pool does not initialize Torch or a graphics driver. The byte limit
covers active leases and cached inputs, excluding weights, outputs and driver caches.
"""
from collections import OrderedDict
from contextlib import contextmanager
from functools import lru_cache
import math
import os
import re
from threading import Lock


_DRIVER_ERRORS = (ImportError, OSError, RuntimeError, TypeError, ValueError, AttributeError,
                  AssertionError, IndexError, MemoryError)
_DEVICE = re.compile(r"(cpu|cuda|mps|metal|directml|dml|xpu)(?::([0-9]{1,3}))?")
_MIB = 1024 ** 2


def _budget():
    """Choose a finite process budget even when an environment setting is invalid."""
    try:
        mib = int(os.getenv("AG_MEDIA_GPU_POOL_MIB", "64"))
    except ValueError:
        mib = 64
    return max(0, min(mib, 4096)) * _MIB


@lru_cache(maxsize=32)
def _directml(index):
    """Load the optional adapter in the worker and test a real transfer and addition."""
    import torch
    import torch_directml

    if index >= torch_directml.device_count():
        raise RuntimeError("Missing DirectML adapter")
    device = torch_directml.device(index)
    if device.type not in ("privateuseone", "dml", "directml") or device.index != index:
        raise RuntimeError("Unexpected DirectML adapter")
    probe = torch.ones(1, device=device)
    if (probe + probe).cpu().item() != 2:
        raise RuntimeError("DirectML device check failed")
    return device


def _address(name):
    """Resolve an explicit address without silently substituting another adapter."""
    import torch

    if isinstance(name, torch.device):
        if name.type == "privateuseone":
            name = f"directml:{name.index or 0}"
        else:
            name = str(name)
    match = _DEVICE.fullmatch(name)
    if match is None:
        raise ValueError("Invalid tensor device")
    family, number = match.groups()
    index = int(number or 0)
    if family == "cpu" and index == 0:
        return torch.device("cpu")
    if os.getenv("AG_MEDIA_PILOT_DEVICE") == "cpu":
        raise RuntimeError("Acceleration disabled")
    if family in ("directml", "dml"):
        return _directml(index)
    if family in ("metal", "mps"):
        if index == 0 and torch.backends.mps.is_available():
            return torch.device("mps")
    elif family in ("cuda", "xpu"):
        api = getattr(torch, family, None)
        if api and api.is_available() and index < api.device_count():
            return torch.device(family, index)
    raise RuntimeError("Requested adapter unavailable")


def resolve_device(name="auto", *, fallback=True):
    """Return a Torch device. Strict mode raises instead of changing the requested route."""
    import torch

    choices = ("cuda", "mps", "directml") if name == "auto" else (name,)
    for choice in choices:
        try:
            return _address(choice)
        except _DRIVER_ERRORS as exc:
            if not fallback and len(choices) == 1:
                raise RuntimeError("Torch device unavailable") from exc
    if not fallback:
        raise RuntimeError("No compatible accelerator")
    return torch.device("cpu")


def _finish(tensor):
    """Wait for accelerator work before returning a buffer to another caller."""
    import torch

    family = tensor.device.type
    if family == "cpu":
        return
    if family == "mps":
        torch.mps.synchronize()
    elif family in ("cuda", "xpu"):
        getattr(torch, family).synchronize(tensor.device)
    elif family in ("privateuseone", "dml", "directml"):
        # DirectML exposes no Torch CUDA stream API. Force queue completion with
        # a blocking read on the leased storage before handing it to another job.
        tensor.reshape(-1)[:1].cpu()
    else:
        raise RuntimeError("Unknown asynchronous backend")


def _layout(shape, dtype):
    """Compute dense storage bytes before admission, rejecting invalid or empty inputs."""
    import torch

    dims = tuple(shape)
    if not dims or any(type(n) is not int or n <= 0 for n in dims):
        raise ValueError("Expected a positive, non-empty tensor shape")
    if not isinstance(dtype, torch.dtype):
        raise ValueError("Expected a Torch dtype")
    item_size = getattr(dtype, "itemsize", None)
    if item_size is None:
        # Some Torch builds paired with DirectML only expose Tensor.element_size.
        item_size = torch.empty((), dtype=dtype, device="meta").element_size()
    return dims, math.prod(dims) * item_size


class AcceleratorPool:
    """Reserve input storage atomically and evict least-recently-used idle tensors first."""

    def __init__(self, budget=64 * _MIB, max_idle=128):
        """Set a byte budget and descriptor cap. Concurrent leases never wait for capacity."""
        if type(budget) is not int or type(max_idle) is not int or min(budget, max_idle) < 0:
            raise ValueError("Invalid accelerator pool bounds")
        self.budget = budget
        self.max_idle = max_idle
        self._lock = Lock()
        self._idle = OrderedDict()
        self._active_bytes = self._idle_bytes = self._peak_bytes = self._leases = 0
        self._hits = self._misses = self._evictions = self._refusals = self._discarded = 0

    def _evict(self):
        """Remove one free entry under the lock without invalidating active leases."""
        _, (_, size, _) = self._idle.popitem(last=False)
        self._idle_bytes -= size
        self._evictions += 1

    def _take(self, key, size):
        """Reserve bytes under the lock, allowing a slow allocation to run outside it."""
        with self._lock:
            if self._active_bytes + size > self.budget:
                self._refusals += 1
                raise RuntimeError("Tensor lease exceeds available pool capacity")
            tensor = None
            for handle in reversed(self._idle):
                if self._idle[handle][0] == key:
                    _, _, tensor = self._idle.pop(handle)
                    self._idle_bytes -= size
                    self._hits += 1
                    break
            if tensor is None:
                self._misses += 1
                while self._active_bytes + self._idle_bytes + size > self.budget:
                    self._evict()
            self._active_bytes += size
            self._leases += 1
            self._peak_bytes = max(self._peak_bytes, self._active_bytes + self._idle_bytes)
            return tensor

    def _release(self, key, size, tensor):
        """Roll back every reservation and only retain clean, completed tensors."""
        with self._lock:
            self._active_bytes -= size
            self._leases -= 1
            if tensor is None:
                self._discarded += 1
            elif self.max_idle:
                if len(self._idle) >= self.max_idle:
                    self._evict()
                self._idle[id(tensor)] = key, size, tensor
                self._idle_bytes += size

    @contextmanager
    def lease(self, shape, dtype, device, *, synchronized=False):
        """Borrow uninitialized scratch. Overwrite before reading and never resize or leak views.

        Callers using synchronized=True must finish all work on every consuming stream,
        e.g. by blocking on dependent CPU output inside this scope. Errors always discard
        the buffer. A refused lease raises RuntimeError so the caller can retry on CPU.
        """
        import torch

        dims, size = _layout(shape, dtype)
        target = resolve_device(device, fallback=False)
        key = target, dtype, dims
        tensor = self._take(key, size)
        reusable = False
        try:
            if tensor is None:
                # A normal tensor is writable both inside and outside inference mode.
                with torch.inference_mode(False):
                    tensor = torch.empty(dims, dtype=dtype, device=target)
            try:
                yield tensor
            except BaseException:
                try:
                    _finish(tensor)
                except _DRIVER_ERRORS:
                    pass
                raise
            if not synchronized:
                _finish(tensor)
            reusable = (tuple(tensor.shape) == dims and tensor.is_contiguous()
                        and tensor.dtype == dtype and not tensor.requires_grad)
        finally:
            self._release(key, size, tensor if reusable else None)

    def clear(self):
        """Drop all idle references, leaving currently checked-out buffers valid."""
        with self._lock:
            self._idle.clear()
            self._idle_bytes = 0

    def stats(self):
        """Return a thread-safe JSON-compatible snapshot without any input content."""
        with self._lock:
            return dict(budget_bytes=self.budget, active_bytes=self._active_bytes,
                        idle_bytes=self._idle_bytes, peak_bytes=self._peak_bytes,
                        active=self._leases, idle=len(self._idle), hits=self._hits,
                        misses=self._misses, evictions=self._evictions,
                        refusals=self._refusals, discarded=self._discarded)


POOL = AcceleratorPool(_budget())
