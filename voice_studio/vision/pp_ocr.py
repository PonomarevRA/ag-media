"""Run the pinned PP-OCRv5 Mobile pair in a separate, reusable CPU worker."""

import atexit
import os
from concurrent.futures import ThreadPoolExecutor, wait
import subprocess
import sys
from threading import Lock
from time import monotonic, monotonic_ns

from voice_studio.vision import track_ocr
from voice_studio.core.analysis_cancel import (AnalysisCancelled, POLL_SECONDS,
                                                acquire_for_analysis, check_cancelled)
from voice_studio.core.optional_runtime import runtime_environment, runtime_ready
from voice_studio.core.pp_memory import estimate_mib
from voice_studio.core.worker_process import worker_command
from voice_studio.model_manager import MANAGER
from voice_studio.provision.assets import PP_OCRV5
from voice_studio.vision.ocr_session import Lane

RUNTIME = "pp-ocrv5"
_LOCK = Lock()
_LANE = Lane()
atexit.register(_LANE.close)


def ready():
    """Poll only the verified installation marker and both file sizes."""
    return runtime_ready(RUNTIME) and all(asset.present() for asset in PP_OCRV5)


def _start():
    """Keep native wheels out of Studio and ignore inherited Python search paths."""
    command = worker_command(sys.executable, "voice_studio.vision.pp_ocr_worker", unbuffered=True)
    command.insert(1, "-I")
    env = runtime_environment(RUNTIME)
    track_ocr.configure_worker(env, track_ocr.use_graph())
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    return subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL)


def _request(lane, pool, job, deadline):
    """Use one crop per exchange so a timeout never discards the completed prefix."""
    stamp, path, bounds, width, height = job
    packet = [str(path), width, height]
    if lane.temporal or os.getenv("AC13_TRACK"):
        full = tuple(bounds or ()) == (0, 0, 1, 1)
        tag = [lane.sequence, stamp] if full and isinstance(stamp, int) else None
        if tag and lane.temporal:
            tag.append(lane.adjacent)
        packet.append(tag)
    future = pool.submit(lane.exchange, lane.process, [packet])
    while not future.done():
        check_cancelled()
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError()
        wait((future,), timeout=min(remaining, POLL_SECONDS))
    check_cancelled()
    return future.result()[0]


def adjacent(jobs, index):
    """Require a nearby full frame in the same batch before loading the split detector."""
    stamp, _, region, width, height = jobs[index]
    if region != (0, 0, 1, 1) or not isinstance(stamp, int):
        return False
    for step in (-1, 1):
        other = index + step
        if not 0 <= other < len(jobs):
            continue
        ms, _, box, w, h = jobs[other]
        if (box == region and (w, h) == (width, height)
                and isinstance(ms, int) and 0 < step * (ms - stamp) <= 125):
            return True
    return False


def _read(lane, jobs, deadline, rows):
    """Reap a broken worker before joining its I/O thread, including on cancellation."""
    # Even a resident child must never reuse an answer across two independent batches.
    active = track_ocr.use_graph()
    if getattr(lane, "temporal", False) != active:
        lane.close()
    lane.temporal = active
    lane.sequence = monotonic_ns()
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="pp-ocr-io") as pool:
        try:
            for index, job in enumerate(jobs):
                check_cancelled()
                if monotonic() >= deadline:
                    break
                if lane.process is None:
                    lane.process = _start()
                if lane.temporal:
                    lane.adjacent = adjacent(jobs, index)
                rows[index] = _request(lane, pool, job, deadline)
        except AnalysisCancelled:
            lane.close()
            raise
        except (OSError, ValueError, subprocess.SubprocessError):
            lane.close()
            check_cancelled()


def read_batch(jobs, *, deadline):
    """Return crop-relative lines in job order within the monotonic deadline.

    A blank crop yields []. Refusal, failure or expiry leaves unfinished
    slots as None. Cancellation reaps an active worker and propagates.
    """
    rows = [None] * len(jobs)
    if not jobs or monotonic() >= deadline or not ready():
        return rows
    try:
        active = track_ocr.use_graph()
        estimate = estimate_mib() if not active or "AC13_MEMORY_MIB" in os.environ else 1280
    except ValueError:
        check_cancelled()
        return rows
    if not acquire_for_analysis(_LOCK, timeout=max(0, deadline - monotonic())):
        return rows
    try:
        # Release the old profile's reservation before admitting a differently sized worker.
        if _LANE.process is not None and getattr(_LANE, "temporal", False) != active:
            MANAGER.retire_idle(RUNTIME)
            _LANE.close()
        # A denied residency lease still permits a single batch with no retained worker.
        with MANAGER.lease(RUNTIME, estimate, _LANE.close) as resident:
            lane = _LANE if resident else Lane()
            try:
                _read(lane, jobs, deadline, rows)
            finally:
                if not resident:
                    lane.close()
        return rows
    finally:
        try:
            # A refused, cancelled or failed child leaves nothing to keep resident.
            if _LANE.process is None:
                MANAGER.retire_idle(RUNTIME)
        finally:
            _LOCK.release()
