"""AC-13 pilot controls for the single-request PP-OCRv5 worker (RapidOCR 3.10.1)."""

import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from rapidocr import RapidOCR
from rapidocr.ch_ppocr_rec import TextRecOutput

from .ocr_reuse import DetectorCache, buffer_pool as _pool


def _recognize_batch(rec, pool, images, indices, ratios, stats=None):
    """Keep one contiguous batch through synchronous inference and CTC decoding."""
    channels, height, width = rec.rec_image_shape
    maximum = max(width / height, max(ratios))
    shape = (len(indices), channels, height, int(height * maximum))
    with pool.lease(shape, np.float32) as batch:
        if batch is None:
            # A very wide line may exceed the retention budget. Never truncate it.
            batch = np.empty(shape, dtype=np.float32)
        for slot, index in enumerate(indices):
            # Preserve RapidOCR normalization and overwrite all padding on reuse.
            batch[slot] = rec.resize_norm_img(images[index], maximum)
        from .rec_memory import recognize_tensors
        return recognize_tensors(rec, batch, ratios, maximum, stats)


def _recognize(rec, pool, images, stats=None):
    """Match RapidOCR's aspect-ratio grouping and restore the original ESLAV crop order."""
    start = perf_counter()
    ratios = [image.shape[1] / image.shape[0] for image in images]
    order = np.argsort(ratios)
    results = [None] * len(images)
    size = rec.rec_batch_num
    for offset in range(0, len(images), size):
        indices = order[offset:offset + size]
        batch_ratios = [ratios[index] for index in indices]
        lines = _recognize_batch(rec, pool, images, indices, batch_ratios, stats)
        for index, line in zip(indices, lines, strict=True):
            results[index] = line
    texts, scores = zip(*results)
    return TextRecOutput(images, texts, scores, (None,) * len(images), perf_counter() - start)


def small_text(boxes, shape, tensor_shape):
    """Measure the shorter edge of each detected line in detector input pixels."""
    scale = np.array([tensor_shape[3] / shape[1], tensor_shape[2] / shape[0]])
    sides = np.diff(boxes[:, :3], axis=1) * scale
    return bool(np.any(np.linalg.norm(sides, axis=2) < 32))


class PilotOCR(RapidOCR):
    """Measure one synchronous image at a time without changing the response protocol."""

    def __init__(self, params):
        """Reject unsupported experiment settings before reporting any measurements."""
        limit = os.environ.get("AC13_DET_MAX")
        batch = os.environ.get("AC13_REC_BATCH")
        trace = os.environ.get("AC13_TRACE")
        buffers = os.environ.get("AC13_BUFFERS")
        if limit and limit not in ("1280", "1600"):
            raise ValueError("Invalid AC13_DET_MAX")
        if batch and batch not in ("2", "4", "6"):
            raise ValueError("Invalid AC13_REC_BATCH")
        if buffers and buffers not in ("0", "1"):
            raise ValueError("Invalid AC13_BUFFERS")
        if trace and not Path(trace).is_absolute():
            raise ValueError("AC13_TRACE requires an absolute path")
        if batch:
            params = {**params, "Rec.rec_batch_num": int(batch)}
        super().__init__(params=params)
        self.protect_small = os.getenv("AC29_SMALL_TEXT") == "1"
        self.small_box = False
        self.temporal_active = False
        self.graph = None
        self.graph_failed = None
        self.tracks = None
        self.det_max = int(limit) if limit else None
        self.trace = Path(trace) if trace else None
        self.pool = _pool() if buffers == "1" else None

    def __call__(self, image, read_ms=0.0):
        """Time the entire OCR call including lazy model loads, excluding trace I/O."""
        self.used_rec = False
        height, width = image.shape[:2]
        self.full_frame = min(width, height) >= 720
        self.row = dict(width=width, height=height, read_ms=read_ms, det_shape=None,
                        det_ms=0.0, rec_ms=0.0, rec_batch=self.cfg.Rec.rec_batch_num,
                        pool=self.pool is not None)
        before = self._counts()
        start = perf_counter()
        try:
            return super().__call__(image)
        finally:
            if self.trace:
                self._write_trace(start, before)

    def trace_reuse(self, image, start, read_ms):
        """Keep a record for skipped frames so measured work reconciles to the manifest."""
        if self.trace:
            height, width = image.shape[:2]
            self.row = dict(width=width, height=height, read_ms=read_ms, det_shape=None,
                            det_ms=0.0, rec_ms=0.0, reused_frame=True)
            self._write_trace(start, self._counts())

    def _write_trace(self, start, before):
        """Append numeric measurements only. I/O failures must not discard OCR output."""
        self.row["ort_policy"] = os.getenv("AG_CONTAINER_ORT_MEMORY", "off")
        self.row["rec_limit"] = int(os.getenv("AG_CONTAINER_REC_COLUMNS", "0"))
        for key, model in (("det", self.text_det), ("rec", self.text_rec)):
            session = getattr(getattr(model, "session", None), "session", None)
            if session is not None and hasattr(session, "get_session_options"):
                pattern = getattr(session.get_session_options(), "enable_mem_pattern", None)
                if isinstance(pattern, bool):
                    self.row[key + "_pattern"] = pattern
        self.row["ocr_ms"] = (perf_counter() - start) * 1000
        for key, value in self._counts().items():
            self.row[key] = value - before[key]
        self.row["pool_bytes"] = self.pool.used if self.pool else 0
        try:
            with self.trace.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(self.row) + "\n")
        except OSError as exc:
            print(f"AC13_TRACE write failed: {exc}", file=sys.stderr)

    def _counts(self):
        """Snapshot pool counters to report deltas for just this image."""
        return {f"pool_{key}": getattr(self.pool, key, 0)
                for key in ("created", "reused", "bypassed")}

    def begin_temporal(self, active, continuous):
        """Reset feature state for new batches, crops, discontinuities and shape changes."""
        if self.graph is not None and (not continuous or not self.temporal_active):
            self.graph.reset()
        if not active or not continuous:
            self.small_box = False
        self.temporal_active = active

    def temporal_detection(self, tensor, session):
        """Reuse exact inputs within this sequence and retain native ORT as a fallback."""
        if getattr(self, "small_box", False):
            # Refresh locally fragile lettering with the native model. A reference
            # predating this full inference cannot be reused when the text goes away.
            self.small_box = False
            if self.graph is not None:
                self.graph.reset()
            self.row["graph"] = {"mode": "guard", "reason": "small_text"}
            return session(tensor)
        if self.graph_failed is None:
            try:
                if self.graph is None:
                    self.graph = DetectorCache(session)
                result = self.graph.run(tensor)
                self.row["graph"] = dict(self.graph.stats)
                return result
            except Exception as error:
                # An unsupported operator must not turn subsequent OCR calls into blanks.
                self.graph = None
                self.graph_failed = type(error).__name__
                print(f"OCR detector reuse disabled: {self.graph_failed}", file=sys.stderr)
        self.row["graph"] = {"mode": "fallback", "reason": self.graph_failed}
        return session(tensor)

    def detect_and_crop(self, img, op_record):
        """Bound crop amplification, apply the configured frame cap and restore detector state."""
        start = perf_counter()
        detector = self._load_det_model()
        session = detector.session
        original = detector.limit_type, detector.limit_side_len

        def record_shape(tensor):
            """Read the actual tensor dimensions after padding and network rounding."""
            self.row["det_shape"] = list(tensor.shape)
            if self.temporal_active:
                return self.temporal_detection(tensor, session)
            return session(tensor)

        try:
            if self.full_frame and self.det_max:
                detector.limit_type, detector.limit_side_len = "max", self.det_max
            elif not self.det_max and os.getenv("AC29_UNIFIED") == "1" and not self.temporal_active:
                # The default minimum-side resize turned a 383x50 label into
                # 5632x736 pixels. Bound that amplification for elongated regions.
                height, width = img.shape[:2]
                if max(height, width) > 2.25 * min(height, width):
                    if max(height, width) > 1600:
                        detector.limit_type, detector.limit_side_len = "max", 1600
                    else:
                        limit = int(1536 * min(height, width) / max(height, width))
                        detector.limit_type, detector.limit_side_len = "min", max(32, limit)
                    self.row["elongated"] = True
            if self.trace or self.temporal_active:
                detector.session = record_shape
            self.row.update(det_type=detector.limit_type, det_limit=detector.limit_side_len)
            result = super().detect_and_crop(img, op_record)
            if self.temporal_active and self.tracks is not None:
                _, detection = result
                self.tracks.place(detection.boxes)
                if self.protect_small:
                    # At stride four, a line thinner than eight feature cells is
                    # particularly sensitive to resampling and low-contrast edits.
                    self.small_box = small_text(detection.boxes, img.shape, self.row["det_shape"])
            return result
        finally:
            detector.session = session
            detector.limit_type, detector.limit_side_len = original
            self.row["det_ms"] = (perf_counter() - start) * 1000

    def recognize_txt(self, img):
        """Use buffered batches only for the worker's line-level recognition."""
        start = perf_counter()
        try:
            self.used_rec = True
            if self.tracks is not None and not self.return_word_box:
                before = self.tracks.stats.copy()
                output = self.tracks.read(self._load_rec_model(), img)
                for key, value in self.tracks.stats.items():
                    self.row[key] = value if key == "rec_peak_pixels" else value - before[key]
                return output
            # One-off regions bypass LineTracks. Apply the same cap to these batches.
            if self.pool is None and os.getenv("AG_CONTAINER_REC_COLUMNS", "0") != "0":
                self.pool = _pool()
            if self.pool is None or self.return_word_box:
                return super().recognize_txt(img)
            return _recognize(self._load_rec_model(), self.pool, img, self.row)
        finally:
            self.row["rec_ms"] = (perf_counter() - start) * 1000
