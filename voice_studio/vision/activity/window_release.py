"""Bound read-only frame mappings to the current activity window."""

import ctypes
import mmap
import os
import sys
import threading

import numpy as np

from voice_studio import inference_pilot
from voice_studio.core.worker_rss import resident_mib


PAGE_BUDGET = 8 << 20


def enabled():
    """Keep stock readers and allocator policy unless the pilot explicitly opts in."""
    return inference_pilot.enabled() and os.getenv("AG_MEDIA_WINDOW_RELEASE") == "1"


class WindowPages:
    """Own one aligned range of a sealed gray spool. Readers can retain individual views."""

    def __init__(self, frames):
        """Check the complete spool before mapping. In-memory and oversized inputs use scratch."""
        self.shape = frames.shape
        self.stride = frames.frame_size
        self.count = frames.count
        # Reserve enough padding for an unaligned first pixel at any frame boundary.
        self.batch = (PAGE_BUDGET - mmap.ALLOCATIONGRANULARITY + 1) // self.stride
        self.mapping = None
        self.mapped = self.closed = self.retained = self.largest = 0
        self.fallback = None
        try:
            frames.storage.flush()
            self.fd = frames.storage.fileno()
            if os.fstat(self.fd).st_size != self.count * self.stride or self.batch < 1:
                self.fallback = "size"
        except (AttributeError, OSError, ValueError):
            self.fallback = "storage"

    def discard(self):
        """Drop this mapping. An exported NumPy buffer owns its final unmap."""
        mapping, self.mapping = self.mapping, None
        if mapping is None:
            return
        try:
            mapping.close()
            self.closed += 1
        except BufferError:
            # np.frombuffer holds a memoryview export until the last slice disappears.
            self.retained += 1

    def read(self, index):
        """Borrow a checked frame by ordinal. A mapping failure selects scratch for this scan."""
        if self.fallback:
            return None
        offset = int(index) * self.stride
        if self.mapping is None or not self.start <= offset < self.end:
            self.discard()
            first = int(index) // self.batch * self.batch
            self.start = first * self.stride
            self.end = min(first + self.batch, self.count) * self.stride
            self.base = self.start - self.start % mmap.ALLOCATIONGRANULARITY
            size = self.end - self.base
            try:
                self.mapping = mmap.mmap(self.fd, size, access=mmap.ACCESS_READ, offset=self.base)
            except (OSError, ValueError, MemoryError, OverflowError):
                self.fallback = "mapping"
                return None
            self.mapped += 1
            self.largest = max(self.largest, size)
        # np.ndarray(buffer=mapping) alone does not prevent an explicit mmap.close().
        pixels = np.frombuffer(self.mapping, np.uint8, self.stride, offset - self.base)
        return pixels.reshape(self.shape)

    def close(self):
        """Report actual closures separately from ranges still borrowed, even on cancellation."""
        self.discard()
        inference_pilot.event("window_pages", pid=os.getpid(), frames=self.count,
                              spool_bytes=self.count * self.stride, largest_mapping=self.largest,
                              mapped=self.mapped, closed=self.closed, retained=self.retained,
                              fallback=self.fallback)


def release_worker_pages():
    """Ask the idle macOS worker allocator to return free pages after a successful window."""
    pid = os.getpid()
    before = resident_mib(pid)
    released = None
    reason = None
    if sys.platform != "darwin" or ctypes.sizeof(ctypes.c_void_p) != 8:
        reason = "platform"
    elif threading.current_thread() is not threading.main_thread() or threading.active_count() != 1:
        reason = "busy"
    else:
        try:
            # macOS malloc/malloc.h defines size_t (malloc_zone_t *, size_t).
            # NULL selects all zones. Zero asks for all presently free pages.
            relief = ctypes.CDLL("/usr/lib/libSystem.B.dylib").malloc_zone_pressure_relief
            relief.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
            relief.restype = ctypes.c_size_t
            released = relief(None, 0)
        except (AttributeError, OSError, ctypes.ArgumentError):
            reason = "unavailable"
    inference_pilot.event("window_release", pid=pid, allocator_bytes=released, skipped=reason,
                          before_mib=before, after_mib=resident_mib(pid))
