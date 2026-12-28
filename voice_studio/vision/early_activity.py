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


def paid_scan(worker, budget):
    """Continue an admitted worker only while its original process owns the memory lease."""
    from voice_studio.core import memory_budget
    from voice_studio.load_monitor import capacity

    if (capacity(2) < 2 or os.getenv("AG_MEDIA_RESIDENT_SCAN") != "1"
            or not getattr(worker, "admitted_scan", False)
            or budget.threads < 12 or budget.resident_mib < 2048 or not flow_schedule.enabled()
            or os.getenv("VOICE_VIDEO_PARALLEL") == "0" or os.getenv("AG_DAG_RSS_MIB")):
        return False
    process = getattr(worker, "process", None)
    if process is None or process.poll() is not None:
        return False
    try:
        # Keep 2 GiB for Studio and a further 2 GiB for speech / the next scene worker.
        return memory_budget.available_mib() >= 4096
    except (memory_budget.MemoryBudgetError, OSError):
        return False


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
            current_plan = MANAGER.plan()
            ready = flow_schedule.can_prepare(current_plan)
            if not done.is_set() and not ready and paid_scan(worker, current_plan):
                event("face_preload_resident", budget=current_plan.resident_mib)
                ready = True
            if done.is_set() or not ready:
                event("face_preload_skip", finished=done.is_set(), overlap=current_plan.overlap,
                      threads=current_plan.threads, budget=current_plan.resident_mib)
                return
        masks = getattr(worker, "scene_masks", None)
        limit = 1 if decoded is not None else 2
        if masks is not None:
            limit = 3
        profile = masks is not None and os.getenv("AG_DAG_PROFILE") == "1"
        if profile:
            from time import perf_counter
            from voice_studio.runtime_policy import span
            started = perf_counter()
        processed = 0
        from voice_studio.load_monitor import capacity
        for index, (_, _, start, end) in enumerate(windows[:limit]):
            if capacity(2) < 2:
                event("face_preload_skip", reason="load")
                break
            if done.is_set() and not finish_scene_tail(worker, windows, index, cancel):
                break
            try:
                report = raw_activity_window(source, None, 0, formats, start, end, [], None, worker,
                                             people_count=people_count, prepare=True)
                if masks is not None and "timeline" in report:
                    masks[start] = report
                    processed += 1
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                import traceback
                site = traceback.extract_tb(exc.__traceback__)[-1]
                event("face_preload_error", reason=type(exc).__name__, site=site.name, line=site.lineno)
                worker.close_child()
                worker.prepared.clear()
                break
        if profile and processed:
            # One interval per lane. A join waits for the slowest, not their sum.
            span("face-preload", started, perf_counter())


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


def retain_scan_owners(workers, plan):
    """Retain already loaded sessions only when all their windows can be reused."""
    from voice_studio.core import memory_budget
    from voice_studio.core.media_resources import resource_override
    from voice_studio.media_dispatch import container_scene_admitted

    if (not container_scene_admitted() or os.getenv("AG_DAG_RSS_MIB")
            or os.getenv("AG_DAG_KEEP_PREPARED") == "0" or len(plan) > 3 * len(workers)
            or resource_override("AG_MEDIA_ACTIVITY_LANES", 3) < 3):
        return False
    for index, worker in enumerate(workers):
        expected = {(start, end) for _, _, start, end in plan[index::len(workers)]}
        if not expected or expected != {key[2:4] for key in worker.prepared}:
            return False
    budget = MANAGER.plan()
    if os.getenv("AG_MEDIA_RESIDENT_SCAN") == "1":
        return all(paid_scan(worker, budget) for worker in workers)
    if not budget.overlap or budget.threads < 12 or budget.resident_mib < 5120:
        return False
    try:
        # These processes are already resident. Never allocate a replacement here.
        return memory_budget.available_mib() >= 2048
    except (memory_budget.MemoryBudgetError, OSError):
        return False


def take_workers(plan, command, width):
    """Join the private sessions once, and only for the same ordered window plan."""
    state = CURRENT.get()
    if not state or state["taken"]:
        return None
    state["taken"] = True
    original_width = len(state["workers"])
    shrink = original_width == 3 and width == 2 and state.get("scene_requested")
    reuse_single = width == 1 and os.getenv("AG_MEDIA_RESIDENT_SCAN") == "1" and not os.getenv("AG_DAG_RSS_MIB")
    if width == 1 and original_width > 1 and (os.getenv("AG_DAG_RSS_MIB") or reuse_single):
        shrink = state.get("scene_requested")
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
    if shrink and (width == 2 or reuse_single) and retain_scan_owners(workers, plan):
        event("activity_keep_owners", owners=original_width, lanes=width)
    elif shrink:
        # Scene masks are plain data on the parent. Retire the surplus native
        # worker before scoring and keep the other scans on their owning pipes.
        for worker in workers[width:]:
            worker.close_child()
        workers = workers[:width]
    if shrink:
        for worker in workers:
            worker.prepared_width = original_width
        event("activity_resize", prepared_lanes=original_width, lanes=width)
    event("activity_prepared", windows=sum(len(w.prepared) for w in workers))
    return workers


def bound_scene_workers(workers, budget):
    """Leave CPU slots for overlapping scene stages and avoid holding freed image buffers."""
    import sys
    from voice_studio.media_dispatch import container_scene_admitted

    setting = os.getenv("AG_DAG_KEEP_PREPARED")
    automatic = setting is None and container_scene_admitted() and not os.getenv("AG_DAG_RSS_MIB")
    if len(workers) != 3 or (not automatic and setting != "1"):
        return
    # Each scoring process may load a separate Torch pool. Leave five CPU slots
    # to the scene, UI and OCR workers, even if all three scanners remain active.
    per_worker = min(6, max(1, (budget.threads - 5) // len(workers)))
    for worker in workers:
        worker.env.setdefault("AG_DAG_SCORE_THREADS", str(per_worker))
        if automatic and sys.platform == "darwin":
            worker.env.setdefault("MallocLargeCache", "0")
    event("overlap_score_budget", workers=len(workers), threads=per_worker, automatic=automatic)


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
        from voice_studio.load_monitor import capacity
        width = capacity(activity_lanes(len(plan)))
        if width < 2:
            yield
            return
        command = worker_command(PYTHON, "voice_studio.workers.light_asd_worker")
        workers = make_workers(stack, command, [VISION], width)
        if scene_masks:
            bound_scene_workers(workers, budget)
        # Keep at most three 11.6 s grayscale windows per lane on disk. Only
        # compact box coordinates and timestamps are returned to the parent.
        if scene_masks and decoded is not None and len(plan) <= width * 3 and budget.resident_mib >= 8192:
            from voice_studio.media_dispatch import container_scene_admitted
            for worker in workers:
                worker.admitted_scan = container_scene_admitted()
                worker.scene_masks = {}
                worker.env["AG_MEDIA_SCENE_MASKS"] = "1"
        speech_width = flow_schedule.shared_speech_width(budget, width) if decoded is not None else None
        if speech_width is not None:
            for worker in workers:
                worker.env["AG_MEDIA_PREPARE_WIDTH"] = str(speech_width)
        parent, connection = CANCELLATION.get() or (None,None)
        done, cancel = Event(), ScanCancellation(parent)
        if scene_masks and decoded is not None and budget.resident_mib >= 8192:
            from voice_studio.vision.proxy_ahead import attach
            attach(stack, workers, plan, done)
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=width,thread_name_prefix="early-face"))
        tasks = [submit_with_context(pool,prepare,w,plan[i::width],source,formats,people_count,
                                     done,cancel,connection,decoded) for i,w in enumerate(workers)]
        if decoded is not None:
            event("flow_schedule", stage="speech-and-faces", lanes=width, cpu=budget.threads,
                  resident_mib=budget.resident_mib)
        from voice_studio.runtime_policy import speech_signal
        token = CURRENT.set(dict(command=command,workers=workers,plan=plan,tasks=tasks,
                                 speech_done=speech_signal(),
                                 done=done,cancel=cancel,taken=False,speech_width=speech_width))
        try:
            yield
        finally:
            done.set()
            cancel.set()
            CURRENT.reset(token)
