"""Reuse decoded scene pixels for the graphics pass, without caching OCR decisions."""

import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import cv2

from voice_studio import inference_pilot
from voice_studio.vision.frame_pool import gray_frame
from voice_studio.vision.graphic_ui_details import graphic_tile_count

MAX_PENDING = 2
MAX_PIXELS = 4 * 1024 * 1024
_RECOVERABLE = (cv2.error, MemoryError, OSError, ValueError, RuntimeError)


class TileCounts:
    """One scene producer followed by a single consumer after the sample loop."""

    def __init__(self, pool, early=None):
        """Keep at most two grayscale inputs and one integer per completed path."""
        self.pool = pool
        self.early = early
        self.reused = 0
        self.pending = deque()
        self.counts = {}
        self.attempted = 0
        self.peak = 0

    def _collect(self):
        """A failed optional computation leaves the original disk path available."""
        path, future = self.pending.popleft()
        try:
            self.counts[path] = future.result()
        except _RECOVERABLE:
            pass

    def submit(self, path, image):
        """Never stall object detection or share a mutable BGR buffer with the worker."""
        self.attempted += 1
        if self.early:
            from voice_studio.vision.scene.early_ui import lookup
            row = lookup(self.early, image)
            if row and type(row.get("tiles")) is int and row["tiles"] >= 0:
                self.counts[path] = row["tiles"]
                self.reused += 1
                return
        while self.pending and self.pending[0][1].done():
            self._collect()
        height, width = image.shape[:2]
        if len(self.pending) >= MAX_PENDING or height * width > MAX_PIXELS:
            return
        try:
            gray = gray_frame(image, cv2)
            future = self.pool.submit(graphic_tile_count, gray)
        except _RECOVERABLE:
            return
        self.pending.append((path, future))
        self.peak = max(self.peak, len(self.pending))

    def finish(self):
        """Join remaining work only when UI selection needs the counts."""
        while self.pending:
            self._collect()
        inference_pilot.event("scene_ui_prefetch", computed=len(self.counts),
                              attempted=self.attempted, peakPending=self.peak, early=self.reused)
        return self.counts


@contextmanager
def graphic_prefetch(allowed, early=None):
    """Respect the scene resource policy and release pending frames on cancellation."""
    if not allowed or not inference_pilot.enabled() or os.getenv("AG_MEDIA_UI_PREFETCH", "1") != "1":
        yield None
        return
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="scene-ui") as pool:
        yield TileCounts(pool, early)
