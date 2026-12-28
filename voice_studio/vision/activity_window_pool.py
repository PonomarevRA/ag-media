"""Schedule Light-ASD windows without sharing native workers or timeline state."""

from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
import os
import sys
from threading import BoundedSemaphore, Event

from voice_studio.core.analysis_cancel import POLL_SECONDS, analysis_cancellation, check_cancelled
from voice_studio.core.media_resources import host_memory_mib, host_threads, pilot_resources
from voice_studio.mod_runtime import submit_with_context
from voice_studio.vision.activity_worker_session import ActivityWorkerSession


def parallel_activity_windows(count):
    """Only amortize a second model process on long enough clips and large hosts."""
    if count < 4 or os.getenv("VOICE_VIDEO_PARALLEL", "1") != "1":
        return False
    budget = pilot_resources()
    cores = budget.threads if budget else host_threads()
    memory = budget.memory_mib if budget else host_memory_mib()
    return cores >= 12 and memory >= 24 * 1024


def first_window(pending):
    """Await the next report in order, surfacing fatal errors in either lane promptly."""
    while True:
        check_cancelled()
        for task in pending:
            if task.done() and task.exception() is not None:
                task.result()
        if pending[0].done():
            return pending.popleft().result()
        waiting = [task for task in pending if not task.done()]
        if waiting:
            wait(waiting, timeout=POLL_SECONDS, return_when=FIRST_COMPLETED)


def activity_lanes(count):
    """Bound independent Light-ASD processes by RAM, CPU and the number of windows."""
    from voice_studio import inference_pilot
    from voice_studio.model_manager import MANAGER
    from voice_studio.core.media_resources import resource_override
    if not parallel_activity_windows(count):
        return 1
    if not inference_pilot.enabled():
        return 2
    limits = MANAGER.plan()
    if not limits.overlap or limits.threads < 12 or limits.memory_mib < 24576:
        return 1
    lanes = 3 if count >= 6 and limits.threads >= 14 and limits.resident_mib >= 8192 else 2
    return resource_override("AG_MEDIA_ACTIVITY_LANES", lanes)


def ordered_windows(plan, command, imports, measure):
    """Yield one ordered result at a time. Callers must close this iterator on early exit."""
    from voice_studio.inference_pilot import event, enabled
    from voice_studio import load_monitor
    from voice_studio.vision.activity_startup import join_font_scan
    width = activity_lanes(len(plan))
    from voice_studio.vision.early_activity import CURRENT, take_workers
    adaptive = enabled() and bool(os.getenv("AG_DAG_RSS_MIB"))
    if adaptive:
        from voice_studio.stream_resources import prepare_scoring, scoring_lanes
        width = scoring_lanes(width, CURRENT.get(), plan, command)
        prepare_scoring(width)
    width = load_monitor.capacity(width)
    event("activity_schedule", lanes=width, windows=len(plan))
    reuse_single = (width == 1 and enabled() and not adaptive
                    and os.getenv("AG_MEDIA_RESIDENT_SCAN") == "1"
                    and (CURRENT.get() or {}).get("scene_requested"))
    if width == 1 and (adaptive or reuse_single):
        ready = take_workers(plan, command, width)
        if ready:
            try:
                for index, window in enumerate(plan):
                    check_cancelled()
                    # Each prepared window belongs to exactly one process. Keep one
                    # scoring call active even when three owners still hold scans.
                    yield measure(window, ready[index % len(ready)])
            finally:
                for worker in ready:
                    worker.close_child()
            return
    if width == 1:
        with ActivityWorkerSession(command, imports) as worker:
            for window in plan:
                check_cancelled()
                yield measure(window, worker)
        return

    stopped = Event()
    # A parked worker owns prepared faces but does not get another CPU slot.
    scoring = (load_monitor.ScoringGate(width) if load_monitor.CURRENT.get() is not None
               else BoundedSemaphore(width))

    def run(window, worker):
        """Let local teardown cancel active decoders without cancelling the parent upload."""
        with analysis_cancellation(stopped), scoring:
            check_cancelled()
            return measure(window, worker)

    with ExitStack() as stack:
        workers = take_workers(plan, command, width)
        if workers is None:
            workers = make_workers(stack, command, imports, width)
        else:
            # With prepared faces the first three clothing workers can race font discovery.
            # Unprepared lanes naturally overlap that one-time work with the initial scan.
            if any(worker.prepared for worker in workers):
                join_font_scan()
            # The outer upload owns these sessions. Free native memory before scene analysis.
            for worker in workers:
                stack.callback(worker.close_child)
        # Join the single-thread lanes before closing their private worker pipes.
        lanes = [stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="asd-lane"))
                 for _ in workers]
        # A second queued wave lets a free lane continue even if an earlier window
        # is still being scored. Output stays ordered and each child remains serial.
        ahead = enabled() and os.getenv("AG_MEDIA_ASD_LOOKAHEAD", "1") == "1"
        capacity = width * 2 if ahead else width
        prepared_width = getattr(workers[0], "prepared_width", width)
        pending = deque()
        try:
            for index, window in enumerate(plan):
                check_cancelled()
                # Keep each surviving scan on its original worker. Distribute
                # missing windows across the reduced pool for normal inference.
                lane = index % prepared_width
                if lane >= len(workers):
                    lane = (index // prepared_width) % width
                pending.append(submit_with_context(lanes[lane], run, window, workers[lane]))
                if len(pending) == capacity:
                    yield first_window(pending)
            while pending:
                yield first_window(pending)
        finally:
            stopped.set()
            for task in pending:
                task.cancel()


def make_workers(stack, command, imports, width):
    """Allocate a private session per lane within the active upload lifetime."""
    from voice_studio.core.media_resources import resource_override
    workers = [stack.enter_context(ActivityWorkerSession(command, imports)) for _ in range(width)]
    for index, worker in enumerate(workers):
        worker.prepared = set()
        if os.getenv("AG_DAG_RSS_MIB") and width > 1:
            # Each process already runs several CPU kernels in parallel. Do not
            # multiply the BLAS thread pools inside every native inference lane.
            for var in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                worker.env.setdefault(var, "1")
            compact = width == 3 and os.getenv("AG_DAG_KEEP_PREPARED") == "1"
            if sys.platform == "darwin" and (compact or index):
                # When retaining a third session, keep all large allocator caches cold.
                worker.env.setdefault("MallocLargeCache", "0")
        worker.env["AG_MEDIA_FLOW_FACE_LANES"] = str(width)
        if width > 2:
            worker.env["AG_MEDIA_VISION_BATCH"] = str(resource_override("AG_MEDIA_VISION_BATCH", 3))
    return workers
