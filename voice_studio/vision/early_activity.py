"""Precompute face tracks within one upload, leaving all speech decisions to the normal stage."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
from threading import Event, Lock
import os
import subprocess

from voice_studio.core.analysis_cancel import CANCELLATION, analysis_cancellation, check_cancelled
from voice_studio.core.worker_process import worker_command
from voice_studio.inference_pilot import event
from voice_studio.mod_runtime import is_replacement, submit_with_context
from voice_studio.model_manager import MANAGER
from voice_studio import flow_schedule
from voice_studio.vision.activity_window_pool import activity_lanes, make_workers
from voice_studio.vision.video_activity_chunks import activity_windows

CURRENT = ContextVar("prepared_activity", default=None)
SLOT = Lock()


def prepare(worker, windows, source, formats, people_count, done, cancel, connection, decoded=None):
    """Prepare at most two windows per lane and stop adding work once speech is ready."""
    from voice_studio.vision.video_revolver import raw_activity_window
    with analysis_cancellation(cancel, connection=connection):
        if decoded is not None:
            # Speech owns the same future and propagates any decoder failure on the main path.
            source = decoded.result()
            check_cancelled()
            if done.is_set() or not flow_schedule.can_prepare(MANAGER.plan()):
                return
            # At most one window per child while ASR and the scene scan share this budget.
            windows = windows[:1]
        for _, _, start, end in windows[:2]:
            if done.is_set():
                break
            try:
                raw_activity_window(source, None, 0, formats, start, end, [], None, worker,
                                    people_count=people_count, prepare=True)
            except (OSError, ValueError, subprocess.SubprocessError):
                worker.close_child()
                worker.prepared.clear()
                break


def take_workers(plan, command, width):
    """Join the private sessions once, and only for the same ordered window plan."""
    state = CURRENT.get()
    if not state or state["taken"]:
        return None
    state["taken"] = True
    state["done"].set()
    if plan != state["plan"] or command != state["command"] or width != len(state["workers"]):
        state["cancel"].set()
        return None
    for task in state["tasks"]:
        check_cancelled()
        task.result()
    workers = state["workers"]
    event("activity_prepared", windows=sum(len(w.prepared) for w in workers))
    return workers


@contextmanager
def preload(source, formats, people_count, *, decoded=None):
    """Use short-lived request-private workers only on hosts with spare capacity."""
    from voice_studio.vision.video_revolver import probe_video, PYTHON, VISION
    from voice_studio.vision.video_scene import ScanCancellation
    budget = MANAGER.plan()
    requested = (flow_schedule.can_prepare(budget) if decoded is not None
                 else os.getenv("AG_MEDIA_PRELOAD_FACES", "0") == "1")
    if (not requested or budget.threads < 12 or budget.resident_mib < 6144 or not budget.overlap
            or is_replacement("vision.visual-batch", "builtin.visual-batch")
            or is_replacement("vision.faces", "builtin.yunet")
            or is_replacement("vision.active-speaker", "builtin.light-asd")
            or not SLOT.acquire(False)):
        yield
        return
    with ExitStack() as stack:
        stack.callback(SLOT.release)
        _, duration = probe_video(source, formats, timing=True)
        plan = list(activity_windows(duration)) if duration else []
        width = activity_lanes(len(plan))
        if width < 2:
            yield
            return
        command = worker_command(PYTHON, "voice_studio.workers.light_asd_worker")
        workers = make_workers(stack, command, [VISION], width)
        speech_width = flow_schedule.shared_speech_width(budget, width) if decoded is not None else None
        if speech_width is not None:
            for worker in workers:
                worker.env["AG_MEDIA_PREPARE_WIDTH"] = str(speech_width)
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=width,thread_name_prefix="early-face"))
        parent, connection = CANCELLATION.get() or (None,None)
        done, cancel = Event(), ScanCancellation(parent)
        tasks = [submit_with_context(pool,prepare,w,plan[i::width],source,formats,people_count,
                                     done,cancel,connection,decoded) for i,w in enumerate(workers)]
        if decoded is not None:
            event("flow_schedule", stage="speech-and-faces", lanes=width, cpu=budget.threads,
                  resident_mib=budget.resident_mib)
        token = CURRENT.set(dict(command=command,workers=workers,plan=plan,tasks=tasks,
                                 done=done,cancel=cancel,taken=False,speech_width=speech_width))
        try:
            yield
        finally:
            done.set()
            cancel.set()
            CURRENT.reset(token)
