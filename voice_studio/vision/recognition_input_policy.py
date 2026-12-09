"""Bound optional photometric corrections to temporary recognition inputs."""

from contextlib import contextmanager
from contextvars import ContextVar
import os
from threading import Lock

RECOGNITION_INPUT_ENV = "VOICE_RECOGNITION_PHOTOMETRY"
OCR_FRAME_SELECTION_ENV = "VOICE_OCR_FRAME_SELECTION"
RECOGNITION_INPUT_REVISION = 1
RETRY_LIMITS = {"ocr": 16, "detector": 8}
MEASUREMENT_LIMITS = {"ocr": 72, "detector": 36}
_ACTIVE = ContextVar("recognition_inputs", default=None)
_PAUSED = ContextVar("recognition_input_paused", default=False)


def ocr_selection_mode(selection=None):
    """Select quality-ranked frame sampling or its unchanged OCR control."""
    setting = os.getenv(OCR_FRAME_SELECTION_ENV) if selection is None else selection
    return "quality" if setting == "quality" else "legacy"


def adaptive_inputs_enabled():
    """Keep a process-level baseline switch for reproducible comparisons."""
    return not _PAUSED.get() and os.environ.get(RECOGNITION_INPUT_ENV, "auto") != "off"


@contextmanager
def suspend_adaptive_inputs():
    """Keep a caller's existing specialized recovery pass separate."""
    token = _PAUSED.set(True)
    try:
        yield
    finally:
        _PAUSED.reset(token)


def current_recognition_inputs():
    """Return the optional collector for the current still image or scene."""
    return _ACTIVE.get()


@contextmanager
def recognition_input_run():
    """Collect one bounded report while leaving source images and workspace copies alone."""
    run = RecognitionInputs()
    token = _ACTIVE.set(run)
    try:
        yield run
    finally:
        _ACTIVE.reset(token)


class RecognitionInputs:
    """Share counters with OCR threads without keeping image pixels."""

    def __init__(self):
        self.enabled = adaptive_inputs_enabled()
        self.counts = {kind: {"measured": 0, "retries": 0, "recovered": 0}
                       for kind in RETRY_LIMITS}
        self.examples = []
        self.lock = Lock()

    def remaining(self, kind):
        """Tell callers whether to spend time measuring another eligible input."""
        with self.lock:
            counts = self.counts[kind]
            if not self.enabled or counts["measured"] >= MEASUREMENT_LIMITS[kind]:
                return 0
            return RETRY_LIMITS[kind] - counts["retries"]

    def measured(self, kind, facts, *, retry=False, time_ms=None):
        """Count evaluated inputs and reserve an applied correction within its budget."""
        with self.lock:
            counts = self.counts[kind]
            counts["measured"] += 1
            if not retry or counts["retries"] >= RETRY_LIMITS[kind]:
                return False
            counts["retries"] += 1
            if sum(example["kind"] == kind for example in self.examples) < 3:
                example = {"kind": kind, **facts}
                if time_ms is not None:
                    example["timeMs"] = time_ms
                self.examples.append(example)
            return True

    def recovered(self, kind, count=1):
        """Count accepted evidence recovered from corrected inputs."""
        with self.lock:
            self.counts[kind]["recovered"] += count

    def summary(self):
        """Publish bounded diagnostics without crop filenames or image data."""
        with self.lock:
            return {"mode": "auto" if self.enabled else "off", "revision": RECOGNITION_INPUT_REVISION,
                    **{kind: dict(values) for kind, values in self.counts.items()},
                    "examples": list(self.examples)}
