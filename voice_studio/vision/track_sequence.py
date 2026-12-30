"""Bound PP reuse to one ordered sequence of full frames in one Studio request."""

from time import perf_counter


class FrameSequence:
    """A small temporal gate, independent of the normal per-image inference path."""

    def __init__(self, mode):
        """The approximate gate is a separate research profile, never implicit."""
        if mode not in ("stable", "exact", "frame", "combo"):
            raise ValueError("Unsupported AC13_TRACK mode")
        self.mode = mode
        self.clear()

    def clear(self):
        """Forget every reference when a request changes or fails."""
        self.temporal = False
        self.previous = None
        self.tracks = None
        self.anchor = None
        self.rows = None
        self.age = 0

    def begin(self, tag, shape):
        """Invalidate on scene boundaries, crops, seeks, long gaps and size changes."""
        if tag is None:
            self.clear()
            return
        sequence, stamp = tag[:2]
        temporal = len(tag) == 3 and tag[2] is True
        if temporal != self.temporal:
            self.clear()
        if self.previous:
            key, last, size = self.previous
            if key != sequence or size != shape or not 0 < stamp - last <= (125 if temporal else 1500):
                self.clear()
        self.temporal = temporal
        self.previous = sequence, stamp, shape
        if self.tracks is None:
            from voice_studio.vision.track_lines import LineTracks
            mode = "exact" if self.mode in ("exact", "frame") else "stable"
            self.tracks = LineTracks("spatial" if temporal else mode)

    def matches(self, image, cv2):
        """Test against the last inferred image, never a chain of predicted frames."""
        if self.anchor is None or self.age >= 3:
            return False
        if self.mode in ("exact", "stable"):
            import numpy as np
            return np.array_equal(self.anchor, image)
        delta = cv2.absdiff(self.anchor, image)
        # Reject local edits even on a large otherwise static screen.
        if max(cv2.mean(delta)) > 1.0 or delta.max() > 24:
            return False
        return cv2.blur(delta, (5, 5)).max() <= 6

    def read(self, model, cv2, image, tag, read_ms, convert):
        """Keep only compact OCR results and a single bounded full-resolution anchor."""
        last = self.previous
        self.begin(tag, image.shape)
        # The detector and recognizer have different lifetimes. Empty text does
        # not invalidate an otherwise useful detector reference.
        if self.temporal or getattr(model, "temporal_active", False) is True:
            continuous = (self.temporal and last and last[0] == tag[0]
                          and last[2] == image.shape and 0 < tag[1] - last[1] <= 125)
            model.begin_temporal(self.temporal, bool(continuous))
        start = perf_counter()
        if self.matches(image, cv2):
            self.age += 1
            model.trace_reuse(image, start, read_ms)
            return self.rows

        model.tracks = self.tracks
        try:
            result = model(image, read_ms=read_ms)
            rows = convert(result, image.shape[1], image.shape[0])
            if not model.used_rec:
                self.tracks = None
        finally:
            model.tracks = None
        self.age = 0
        self.anchor = None
        self.rows = None
        if tag is not None and image.nbytes <= 8 * 1024 * 1024 and rows:
            # Snapshot ownership even if a decoder later recycles its input buffer.
            self.anchor = image.copy()
            self.rows = rows
        return rows
