"""Opt-in Metal preprocessing for a BGR detector with a 256 x 3 normalization LUT."""
import ctypes as ct
import os
from pathlib import Path
import sys

import numpy as np


LIBRARY = Path(__file__).resolve().parents[2] / "var/metal/flow.dylib"


class Metal:
    """The native library owns a shared process-wide 64 MiB pool of GPU buffers."""

    def __init__(self):
        """Load the locally compiled library only when explicitly requested."""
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
        self.blob = np.empty((1, 3, side, side), np.float32)
        self.checked = False

    def prepare(self, resized, left, top, *, target=None):
        """Verify the first output exactly. On any failure use CPU for this and future frames."""
        if self.metal is not None:
            try:
                dest = self.blob[0] if target is None else target
                self.metal.apply(resized, dest, self.lut, left, top)
                if not self.checked:
                    expected = self.cpu.prepare(resized, left, top)
                    if not np.array_equal(expected[0], dest):
                        raise ValueError("First Metal result diverged")
                    self.checked = True
                return self.blob if target is None else target
            except (OSError, RuntimeError, TypeError, ValueError, ct.ArgumentError):
                self.metal = None
        return self.cpu.prepare(resized, left, top, target=target)


def optional_scratch(cpu, lut, side):
    """Preserve the default path unless explicitly opted in on a GPU-enabled pilot."""
    if (os.getenv("AG_MEDIA_FLOW_METAL") != "1" or os.getenv("AG_MEDIA_PILOT") != "1"
            or os.getenv("AG_MEDIA_PILOT_DEVICE") == "cpu"):
        return cpu
    try:
        return CheckedScratch(cpu, lut, side, Metal())
    except (OSError, AttributeError):
        return cpu
