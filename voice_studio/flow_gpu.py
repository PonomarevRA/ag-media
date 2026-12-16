"""Device-qualified Metal preprocessing for a BGR detector with a 256 x 3 normalization LUT."""
import ctypes as ct
import os
from voice_studio.inference_pilot import accelerator_dir
import sys
from statistics import median
from threading import Lock
from time import perf_counter_ns

import numpy as np


LIBRARY = accelerator_dir() / "flow.dylib"


class Metal:
    """The native library owns a shared process-wide 64 MiB pool of GPU buffers."""

    def __init__(self):
        """Load the locally compiled library for a GPU-capable pilot."""
        if sys.platform != "darwin" or LIBRARY.is_symlink():
            raise OSError("Metal is unavailable")
        self.lib = ct.CDLL(str(LIBRARY))
        self.lib.ag_flow_prepare.argtypes = [ct.c_void_p] * 3 + [ct.c_ssize_t] * 6
        self.lib.ag_flow_prepare.restype = ct.c_int32
        self.lib.ag_flow_stats.argtypes = [ct.POINTER(ct.c_int64)]
        self.lib.ag_flow_stats.restype = ct.c_int32
        self.stats()

    def stats(self):
        """Account for explicit Metal allocations only, in bytes."""
        out = (ct.c_int64 * 6)()
        if self.lib.ag_flow_stats(out) != 1:
            raise OSError("No available Metal device")
        return dict(zip(("held", "active", "peak", "hits", "misses", "kernels"), out))

    def apply(self, src, dest, lut, left, top, *, reuse=True):
        """Validate all native pointer extents, strides and dtypes before entering Swift."""
        if src.ndim != 3 or src.shape[2] != 3 or src.dtype != np.uint8:
            raise ValueError("Expected uint8 HWC")
        if dest.ndim != 3:
            raise ValueError("Expected three-dimensional output")
        side = dest.shape[-1]
        if dest.shape != (3, side, side) or dest.dtype != np.float32 or not dest.flags.writeable:
            raise ValueError("Expected writable float32 CHW")
        if lut.shape != (256, 3) or lut.dtype != np.float32:
            raise ValueError("Expected float32 LUT")
        for a in (src, dest, lut):
            if not a.flags.c_contiguous or not a.flags.aligned:
                raise ValueError("Expected contiguous aligned storage")
        h, w, _ = src.shape
        if not (0 < side <= 2048 and w and h and 0 <= top <= side-h and 0 <= left <= side-w):
            raise ValueError("Invalid letterbox geometry")
        status = self.lib.ag_flow_prepare(src.ctypes.data, dest.ctypes.data, lut.ctypes.data,
                                          w, h, int(left), int(top), side, int(reuse))
        if status != 1:
            raise RuntimeError("Metal preprocessing unavailable")


class CheckedScratch:
    """Use one instance per detector, returning the same reusable views as the CPU adapter."""

    def __init__(self, cpu, lut, side, metal):
        """Each detector owns its output while all detectors share the Metal arena."""
        self.cpu, self.metal = cpu, metal
        self.lut = np.ascontiguousarray(lut.reshape(256, 3), dtype=np.float32)
        self.side = side
        self._blob = None
        self.checked = False

    @property
    def blob(self):
        """A batch lane writes to external slots and never needs a persistent scalar output."""
        if self._blob is None:
            self._blob = np.empty((1, 3, self.side, self.side), np.float32)
        return self._blob

    def prepare(self, resized, left, top, *, target=None):
        """Verify the first output exactly. On any failure use CPU for this and future frames."""
        if self.metal is not None:
            try:
                dest = self.blob[0] if target is None else target
                self.metal.apply(resized, dest, self.lut, left, top)
                if not self.checked:
                    expected = np.empty_like(dest)
                    self.cpu.prepare(resized, left, top, target=expected)
                    if not np.array_equal(expected, dest):
                        raise ValueError("First Metal result diverged")
                    self.checked = True
                return self.blob if target is None else target
            except (OSError, RuntimeError, TypeError, ValueError, ct.ArgumentError):
                self.metal = None
        return self.cpu.prepare(resized, left, top, target=target)


# One synchronous probe per shape and normalization table, even if NanoDet forks
# four preprocessing lanes at once. Only the verdict is shared, never the blob.
_PROBE_LOCK = Lock()
_DECISIONS = {}


def probe(cpu, metal, lut, side, *, clock=perf_counter_ns):
    """Check every channel, padding and layout. Time complete transfers and synchronization."""
    table = np.ascontiguousarray(lut.reshape(256, 3), dtype=np.float32)
    output = np.empty((3, side, side), np.float32)
    expected = np.empty_like(output)
    short = max(1, side * 9 // 16)
    cpu_times, metal_times = [], []
    for height, width in ((side, short), (short, side), (side, side)):
        pixels = np.arange(height * width * 3, dtype=np.uint8).reshape(height, width, 3)
        left, top = (side - width) // 2, (side - height) // 2
        # Warm the pipeline and allocate both workspaces before timing.
        cpu.prepare(pixels, left, top, target=expected)
        metal.apply(pixels, output, table, left, top)
        if not np.array_equal(expected, output):
            return dict(approved=False, reason="mismatch")
        for trial in range(6):
            for use_gpu in (trial % 2 == 0, trial % 2 != 0):
                begin = clock()
                if use_gpu:
                    metal.apply(pixels, output, table, left, top)
                    metal_times.append(clock() - begin)
                else:
                    cpu.prepare(pixels, left, top, target=expected)
                    cpu_times.append(clock() - begin)
            if not np.array_equal(expected, output):
                return dict(approved=False, reason="unstable")
    cpu_ns, gpu_ns = median(cpu_times), median(metal_times)
    # Require both a margin and repeated wins, not a single lucky dispatch.
    wins = sum(gpu < ref for ref, gpu in zip(cpu_times, metal_times))
    approved = gpu_ns * 1.1 < cpu_ns and wins >= 14
    return dict(approved=approved, reason="faster" if approved else "cost",
                cpu_us=cpu_ns / 1000, metal_us=gpu_ns / 1000, wins=wins, pairs=len(cpu_times))


def optional_scratch(cpu, lut, side):
    """Keep CPU unless a locally built Metal kernel passes the paired device test."""
    if (os.getenv("AG_MEDIA_FLOW_METAL", "auto") not in ("auto", "1")
            or os.getenv("AG_MEDIA_PILOT") != "1" or os.getenv("AG_MEDIA_PILOT_DEVICE") == "cpu"
            or sys.platform != "darwin" or not LIBRARY.is_file()):
        return cpu
    from voice_studio import inference_pilot
    key = (side, lut.tobytes())
    with _PROBE_LOCK:
        if key not in _DECISIONS:
            metal = None
            try:
                metal = Metal()
                result = probe(cpu, metal, lut, side)
            except (OSError, AttributeError, RuntimeError, TypeError, ValueError, ct.ArgumentError):
                result = dict(approved=False, reason="unavailable")
            _DECISIONS[key] = metal if result["approved"] else None
            inference_pilot.event("flow_metal", side=side, **result)
        selected = _DECISIONS[key]
    return CheckedScratch(cpu, lut, side, selected) if selected is not None else cpu
