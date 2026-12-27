"""Precompute face tracks within one upload, leaving all speech decisions to the normal stage."""
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
from threading import Event, Lock
import os
import subprocess

from voice_studio.core.analysis_cancel import CANCELLATION, POLL_SECONDS, analysis_cancellation, check_cancelled
from voice_studio.core.worker_process import worker_command
from voice_studio.inference_pilot import event
from voice_studio.mod_runtime import is_replacement, submit_with_context
from voice_studio.model_manager import MANAGER
from voice_studio import flow_schedule
from voice_studio.vision.activity_window_pool import activity_lanes, make_workers
from voice_studio.vision.video_activity_chunks import activity_windows

CURRENT = ContextVar("prepared_activity", default=None)
SLOT = Lock()


def warm_imports(worker):
    """Warm the same private lane used for prepare and consume. Never retry speculative IO."""
    from voice_studio.vision.video_revolver import ASD_WEIGHTS
    from time import perf_counter

    if os.getenv("AG_MEDIA_SCENE_WARMUP", "1") != "1" or os.getenv("AG_MEDIA_ASD_PRELOAD", "1") != "1":
        return True
    check_cancelled()
    start = perf_counter()
    try:
        reply = worker.request(["--warm-imports", ASD_WEIGHTS], 15)
        if not reply.get("ready"):
            worker.close_child()
            return False
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        # request() retires its child on every transport failure. The foreground
        # may start one replacement later, using the ordinary unprepared route.
        event("scene_warmup_miss", reason=type(exc).__name__)
        return False
    event("scene_warmup", elapsed_ms=round((perf_counter() - start) * 1000))
    return True


def prepare(worker, windows, source, formats, people_count, done, cancel, connection, decoded=None):
    """Bound staged windows per lane and stop adding work once speech is ready."""
    from voice_studio.vision.video_revolver import raw_activity_window
    with analysis_cancellation(cancel, connection=connection):
        if decoded is not None:
            if hasattr(worker, "scene_masks") and not done.is_set() and not decoded.done():
                if not warm_imports(worker):
                    return
                while not decoded.done():
                    check_cancelled()
                    if done.is_set():
                        return
                    wait((decoded,), timeout=POLL_SECONDS)
            # Speech owns the same future and propagates any decoder failure on the main path.
            source = decoded.result()
            check_cancelled()
            if done.is_set() or not flow_schedule.can_prepare(MANAGER.plan()):
                return
        masks = getattr(worker, "scene_masks", None)
        limit = 1 if decoded is not None else 2
        if masks is not None:
            limit = 3
        for index, (_, _, start, end) in enumerate(windows[:limit]):
            if done.is_set() and not finish_scene_tail(worker, windows, index, cancel):
                break
            try:
                report = raw_activity_window(source, None, 0, formats, start, end, [], None, worker,
                                             people_count=people_count, prepare=True)
                if masks is not None and "timeline" in report:
                    masks[start] = report
            except (OSError, ValueError, subprocess.SubprocessError):
                worker.close_child()
                worker.prepared.clear()
                break


def finish_scene_tail(worker, windows, index, cancel):
    """Complete one short mask window after speech, only for an admitted scene.

    Abandoning the last fraction of a window blocks the entire scene until
    speaker scoring finishes. Never wait for a full new window on this path.
    """
    if not getattr(worker, "finish_scene_tail", False) or cancel.is_set():
        return False
    if not index or index != len(windows) - 1 or len(worker.scene_masks) != index:
        return False
    _, _, start, end = windows[index]
    return 0 < end - start <= 2000


def take_workers(plan, command, width):
    """Join the private sessions once, and only for the same ordered window plan."""
    state = CURRENT.get()
    if not state or state["taken"]:
        return None
    state["taken"] = True
    original_width = len(state["workers"])
    shrink = original_width == 3 and width == 2 and state.get("scene_requested")
    if plan != state["plan"] or command != state["command"] or (width != original_width and not shrink):
        state["cancel"].set()
        state["done"].set()
        return None
    if state.get("scene_requested"):
        for worker in state["workers"]:
            worker.finish_scene_tail = True
    state["done"].set()
    for task in state["tasks"]:
        check_cancelled()
        task.result()
    workers = state["workers"]
    if shrink:
        # Scene masks are plain data on the parent. Retire the surplus native
        # worker before scoring and keep the other scans on their owning pipes.
        for worker in workers[width:]:
            worker.close_child()
        workers = workers[:width]
        for worker in workers:
            worker.prepared_width = original_width
        event("activity_resize", prepared_lanes=original_width, lanes=width)
    event("activity_prepared", windows=sum(len(w.prepared) for w in workers))
    return workers


@contextmanager
def preload(source, formats, people_count, *, decoded=None, scene_masks=False):
    """Use short-lived request-private workers only on hosts with spare capacity."""
    from voice_studio.vision.video_revolver import probe_video, PYTHON, VISION
    from voice_studio.vision.scene.decoding import ScanCancellation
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
        # Keep at most three 11.6 s grayscale windows per lane on disk. Only
        # compact box coordinates and timestamps are returned to the parent.
        if scene_masks and decoded is not None and len(plan) <= width * 3 and budget.resident_mib >= 8192:
            for worker in workers:
                worker.scene_masks = {}
                worker.env["AG_MEDIA_SCENE_MASKS"] = "1"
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
