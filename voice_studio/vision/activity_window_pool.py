"""Schedule Light-ASD windows without sharing native workers or timeline state."""

from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
import os
from threading import Event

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


def ordered_windows(plan, command, imports, measure):
    """Yield one ordered result at a time. Callers must close this iterator on early exit."""
    if not parallel_activity_windows(len(plan)):
        with ActivityWorkerSession(command, imports) as worker:
            for window in plan:
                check_cancelled()
                yield measure(window, worker)
        return

    stopped = Event()

    def run(window, worker):
        """Let local teardown cancel both decoders without cancelling the parent upload."""
        with analysis_cancellation(stopped):
            return measure(window, worker)

    with ExitStack() as stack:
        workers = [stack.enter_context(ActivityWorkerSession(command, imports)) for _ in range(2)]
        # Join the two single-thread lanes before closing their private worker pipes.
        lanes = [stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="asd-lane"))
                 for _ in workers]
        pending = deque()
        try:
            for index, window in enumerate(plan):
                check_cancelled()
                lane = index % 2
                pending.append(submit_with_context(lanes[lane], run, window, workers[lane]))
                if len(pending) == 2:
                    yield first_window(pending)
            if pending:
                yield first_window(pending)
        finally:
            stopped.set()
            for task in pending:
                task.cancel()
