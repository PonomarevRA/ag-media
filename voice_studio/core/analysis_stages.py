"""Report real analysis boundaries to optionally subscribed media clients."""

from contextlib import contextmanager
from threading import Lock
from time import monotonic

from voice_studio.core.analysis_cancel import AnalysisCancelled, acquire_for_analysis, check_cancelled
from voice_studio.core.analysis_runs import stage_error

MAX_ACTIVITY_CUES = 64


def ignore_progress(event):
    """Keep internal and existing JSON callers independent of the progress transport."""


def serialized_progress(emit):
    """Keep progress records intact when independent stages overlap."""
    lock = Lock()

    def notify(event):
        """Deliver one complete event under the same lock as sibling stages."""
        with lock:
            emit(event)

    return notify


@contextmanager
def queued_stage_slot(slot, emit, name, *, already_started=False):
    """Wait for a bounded video worker to finish and expose contention as progress."""
    queued = not slot.acquire(blocking=False)
    if queued:
        emit({"stage": name, "state": "queued",
              "reason": "Ждём завершения другого этапа анализа видео."})
        acquire_for_analysis(slot)
    try:
        check_cancelled()
        if queued and already_started:
            emit({"stage": name, "state": "running"})
        yield
    finally:
        slot.release()


@contextmanager
def stage(emit, name):
    """Emit the start and outcome of one stage, including its measured wall time."""
    check_cancelled()
    started = monotonic()
    status = {"state": "done"}
    emit({"stage": name, "state": "running"})
    try:
        yield status
    except (AnalysisCancelled, BrokenPipeError, ConnectionResetError):
        status["state"] = "running"
        raise
    except Exception as error:
        status.update(state="failed", error=stage_error(error))
        raise
    finally:
        if status["state"] != "running":
            emit({"stage": name, **status, "elapsedMs": round((monotonic() - started) * 1000)})

