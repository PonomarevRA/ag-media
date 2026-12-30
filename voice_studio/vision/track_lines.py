"""Clip-local line reuse for the synchronous RapidOCR 3.10.1 ESLAV pilot."""

from dataclasses import dataclass
from math import ceil
from time import perf_counter

import cv2
import numpy as np
from rapidocr.ch_ppocr_rec import TextRecOutput

from voice_studio.vision.rec_memory import recognize_tensors


@dataclass(frozen=True)
class _Anchor:
    """Keep the original REC input and decision until the next real recognition."""

    tensor: np.ndarray
    line: tuple[str, float]
    frame: int
    rect: tuple | None = None


def _stable(tensor, anchor, width):
    """Reject local glyph edits even when most of a long line stays unchanged."""
    if any(char.isdigit() for char in anchor.line[0]):
        return False
    # REC maps pixel values 0..255 to -1..1. Exclude padding from the mean.
    delta = np.abs(tensor[:, :, :width] - anchor.tensor[:, :, :width])
    if delta.max() > 32 / 127.5 or delta.mean() > 2 / 127.5:
        return False
    # Test overlapping windows per channel so a changed stroke cannot be
    # diluted by the rest of the image or fall between disjoint tiles.
    for channel in delta:
        if cv2.blur(channel, (4, 4)).max() > 8 / 127.5:
            return False
    return True


def same_location(first, second):
    """Keep motion within a line height and require substantial horizontal overlap."""
    if first is None or second is None:
        return False
    x, y, w, h = first
    u, v, a, b = second
    if min(w, h, a, b) <= 0 or abs(h - b) > 0.2 * min(h, b):
        return False
    return abs(x - u) <= min(.28 * w, 1.5 * h) and abs(y - v) <= .45 * h


class LineTracks:
    """Track consecutive lists of crops by appearance. Use one instance per clip."""

    MAX_AGE = 8
    MAX_LINES = 64
    MAX_BYTES = 8 * 1024 * 1024
    MIN_SCORE = 0.95

    def __init__(self, mode):
        """Select exact REC equality or allow small visual noise on nonnumeric lines."""
        if mode not in ("exact", "stable", "spatial"):
            raise ValueError("Unknown line tracking mode")
        self.mode = mode
        self.rectangles = []
        self.stats = dict(hits=0, stable_hits=0, lines=0, batches=0,
                          rec_calls=0, rec_splits=0, rec_peak_pixels=0)
        self._frame = 0
        self._rec = None
        self._anchors = {}

    def place(self, boxes):
        """Associate the current quadrilaterals with REC crops before aspect-ratio sorting."""
        self.rectangles = []
        for box in boxes:
            x, y = box.min(axis=0)
            w, h = box.max(axis=0) - (x, y)
            self.rectangles.append((float(x), float(y), float(w), float(h)))

    def _match(self, tensor, width, rect):
        """Consume at most one previous track, preferring exact padded tensors."""
        candidates = self._anchors.get((tensor.shape, width), [])
        if self.mode == "spatial":
            # Ambiguous overlapping boxes and glyph changes invalidate propagation.
            nearby = [i for i, item in enumerate(candidates) if same_location(rect, item.rect)]
            if len(nearby) != 1:
                return None
            pos = nearby[0]
            anchor = candidates[pos]
            if not np.array_equal(tensor, anchor.tensor):
                if not _stable(tensor, anchor, width):
                    return None
                self.stats["stable_hits"] += 1
            return candidates.pop(pos)
        for pos, anchor in enumerate(candidates):
            if np.array_equal(tensor, anchor.tensor):
                return candidates.pop(pos)
        if self.mode == "stable":
            match = None
            for pos, anchor in enumerate(candidates):
                if _stable(tensor, anchor, width):
                    if match is not None:
                        return None  # Ambiguous association. Recognize this crop.
                    match = pos
            if match is not None:
                self.stats["stable_hits"] += 1
                return candidates.pop(match)
        return None

    def _retain(self, anchor, width):
        """Bound retained tensors and force periodic refresh even on repeated hits."""
        text, score = anchor.line
        if not text.strip() or not (self.MIN_SCORE <= score <= 1.0):
            return
        if self._frame - anchor.frame >= self.MAX_AGE - 1:
            return
        size = anchor.tensor.nbytes
        if self._count >= self.MAX_LINES or self._bytes + size > self.MAX_BYTES:
            return
        key = (anchor.tensor.shape, width)
        self._next.setdefault(key, []).append(anchor)
        self._bytes += size
        self._count += 1

    def _batch(self, rec, images, indices, ratios, results):
        """Remove hits only after fixing the original batch's padded tensor width."""
        _, height, base_width = rec.rec_image_shape
        maximum = max(base_width / height, max(ratios[i] for i in indices))
        misses = []
        tensors = []
        for i in indices:
            tensor = rec.resize_norm_img(images[i], maximum)
            width = min(tensor.shape[2], ceil(height * ratios[i]))
            rect = self.rectangles[i] if self.mode == "spatial" else None
            anchor = self._match(tensor, width, rect)
            if anchor is None:
                misses.append((i, width))
                tensors.append(tensor)
            else:
                results[i] = anchor.line
                self._retain(anchor, width)
                self.stats["hits"] += 1

        if not misses:
            return
        self.stats["batches"] += 1
        miss_ratios = [ratios[i] for i, _ in misses]
        lines = recognize_tensors(rec, tensors, miss_ratios, maximum, self.stats)
        for (i, width), tensor, line in zip(misses, tensors, lines, strict=True):
            results[i] = line
            rect = self.rectangles[i] if self.mode == "spatial" else None
            self._retain(_Anchor(tensor, line, self._frame, rect), width)

    def read(self, rec, images):
        """Recognize one frame in RapidOCR ratio order and return lines in crop order."""
        start = perf_counter()
        if isinstance(images, np.ndarray):
            images = [images]
        if self.mode == "spatial" and len(self.rectangles) != len(images):
            self.rectangles = [None] * len(images)
        if self._rec is not rec:
            self._anchors.clear()
            self._rec = rec
        self._frame += 1
        self.stats["lines"] += len(images)
        self._next = {}
        self._count = self._bytes = 0
        results = [None] * len(images)
        try:
            ratios = [image.shape[1] / image.shape[0] for image in images]
            order = np.argsort(ratios)
            size = rec.rec_batch_num
            for offset in range(0, len(images), size):
                self._batch(rec, images, order[offset:offset + size], ratios, results)
        except Exception:
            self._anchors.clear()
            self._next.clear()
            raise
        self._anchors = self._next
        texts, scores = zip(*results) if results else ((), ())
        return TextRecOutput(images, texts, scores, (None,) * len(images), perf_counter() - start)
