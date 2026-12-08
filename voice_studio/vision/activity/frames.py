"""Spool decoded frames and measure activity cuts on their original clock."""

from typing import BinaryIO

import cv2
import numpy as np

from voice_studio.vision.adaptive_faces import ScanFrame


class GrayFrames:
    """Keep decoded image bytes on a temporary file rather than in the worker heap."""

    def __init__(self, storage: BinaryIO, width: int, height: int):
        self.storage = storage
        self.shape = (height, width)
        self.frame_size = width * height
        self.count = 0

    def append(self, frame):
        """Write one packed grayscale frame during the sequential scan."""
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
