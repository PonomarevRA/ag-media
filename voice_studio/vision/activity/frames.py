"""Spool decoded frames and measure activity cuts on their original clock."""

from contextlib import contextmanager
import mmap
import os
from typing import BinaryIO

import cv2
import numpy as np

from voice_studio.vision.adaptive_faces import ScanFrame
from voice_studio.vision.activity import window_release


def detection_depth(workers, size, plan, target_mib):
    """Let YuNet advance during tracking stalls, bounding extra BGR and gray storage per lane."""
    base = 2 * workers
    if not size or target_mib < 4096 or not plan.overlap or plan.threads < 12:
        return base
    pixel_mib = 32
    if plan.resident_mib < 8192:
        if os.getenv("AG_DAG_SMOOTH_LEAD") != "1":
            return base
        # Reuse the 6 GiB admission floor for concurrent face preparation.
        # Give each lane at most 1/64 of the headroom up to the original cap.
        pixel_mib = max(0, plan.resident_mib - 6144) // 64
    width, height = size
    if width <= 0 or height <= 0:
        return base
    # No more than one second of frames or 32 MiB of extra pixels per lane.
    extra = min(24, (pixel_mib * 1024**2) // (4 * width * height))
    return base + extra


class GrayFrames:
    """Keep decoded image bytes on a temporary file rather than in the worker heap."""

    def __init__(self, storage: BinaryIO, width: int, height: int):
        """Bind one packed grayscale spool to its pixel dimensions and private scoring reader."""
        self.storage = storage
        self.shape = (height, width)
        self.frame_size = width * height
        self.count = 0
        self._pixels = None
        self._pages = None
        self.views = 0

    @contextmanager
    def scoring(self):
        """Release the current window reader on every exit without invalidating borrowed crops."""
        size = self.count * self.frame_size
        if self._pages is not None:
            raise RuntimeError("Cannot replace an active frame reader")
        if size and window_release.enabled():
            self._pages = window_release.WindowPages(self)
            try:
                yield
            finally:
                pages, self._pages = self._pages, None
                pages.close()
            return
        if (os.getenv("AG_MEDIA_PILOT") == "1" and os.getenv("AG_DAG_GRAY_VIEW") == "1"
                and 0 < size <= 96 * 1024**2):
            try:
                self.storage.flush()
                mapping = mmap.mmap(self.storage.fileno(), size, access=mmap.ACCESS_READ)
                self._pixels = np.frombuffer(mapping, np.uint8).reshape(self.count, *self.shape)
            except (OSError, ValueError, MemoryError):
                self._pixels = None
        try:
            yield
        finally:
            # A slice retains the mapping even after the worker leaves the scope.
            self._pixels = None

    def borrow(self, index, scratch):
        """Borrow immutable pixels, or fill the caller's reusable buffer."""
        if not 0 <= index < self.count:
            raise IndexError(index)
        if self._pages is not None:
            frame = self._pages.read(index)
            if frame is not None:
                self.views += 1
                return frame
        if self._pixels is not None:
            self.views += 1
            return self._pixels[index]
        self.read_into(index, scratch.frame_bytes)
        return scratch.frame

    def append(self, frame):
        """Write one packed grayscale frame during the sequential scan."""
        if self._pixels is not None or self._pages is not None:
            raise RuntimeError("Cannot append to a mapped frame window")
        self.storage.write(memoryview(frame))
        self.count += 1

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        if not 0 <= index < self.count:
            raise IndexError(index)
        self.storage.seek(index * self.frame_size)
        raw = self.storage.read(self.frame_size)
        return np.frombuffer(raw, dtype=np.uint8).reshape(self.shape)

    def read_into(self, index, target):
        """Read into caller-owned scratch for consumers that finish before the next frame."""
        if not 0 <= index < self.count:
            raise IndexError(index)
        if len(target) != self.frame_size:
            raise ValueError("Grayscale frame buffer has the wrong size.")
        self.storage.seek(index * self.frame_size)
        filled = self.storage.readinto(target)
        if filled != self.frame_size:
            raise ValueError("Incomplete grayscale frame spool.")


def source_frames(video, frames, height):
    """Decode the original frame clock and reuse the cut-only image masks across frames."""
    reduced = (np.empty((32, 32), dtype=np.uint8), np.empty((32, 32), dtype=np.uint8))
    difference = np.empty_like(reduced[0])
    mask = np.empty_like(difference)
    top, bottom = height // 4, height * 7 // 10
    while True:
        success, frame = video.read()
        if not success:
            return
        number = len(frames)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frames.append(gray)
        # The central crop excludes static repost UI.
        slot = number % 2
        cv2.resize(gray[top:bottom], (32, 32), dst=reduced[slot], interpolation=cv2.INTER_AREA)
        cut, suspect = number == 0, False
        if number:
            cv2.absdiff(reduced[slot], reduced[1 - slot], dst=difference)
            cv2.compare(difference, 45, cv2.CMP_GT, dst=mask)
            large_change = cv2.countNonZero(mask) / mask.size
            mean_change = cv2.mean(difference)[0]
            cut = large_change >= .39 and mean_change >= 34
            suspect = not cut and large_change >= .22 and mean_change >= 24
        # Both full-size images remain owned by the frame for adaptive detection.
        yield ScanFrame(number, frame, cut, suspect, gray)
