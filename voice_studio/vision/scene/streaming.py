"""Overlap discardable image computations with the existing face-window producer."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
import os
from time import perf_counter

from voice_studio import runtime_policy
from voice_studio.core.analysis_cancel import AnalysisCancelled, check_cancelled
from voice_studio.inference_pilot import event
from voice_studio.mod_runtime import submit_with_context


class PhaseTimes:
    """Measure elapsed time inside one worker without changing any report fields."""

    def __init__(self):
        """Use a monotonic clock for the stages that run on the main scene thread."""
        self.started = perf_counter()
        self.values = {}

    def end(self, stage):
        """Charge only work since the previous boundary, including waits."""
        now = perf_counter()
        self.values[stage] = round((now - self.started) * 1000)
        self.started = now

    def publish(self, label="scene_phases_ms"):
        """Emit only counters to the upload's private event file."""
        if os.getenv("AG_DAG_PROFILE") == "1" or os.getenv("AG_MEDIA_PILOT_EVENTS"):
            event(label, **self.values)


def _observe(label, fn, *args):
    """Keep timing local to this upload. Never let a proposal replace the fallback."""
    started = perf_counter()
    try:
        return fn(*args)
    except (AnalysisCancelled, BrokenPipeError, ConnectionResetError):
        raise
    except Exception as exc:
        event("stream_skip", label=label, reason=type(exc).__name__)
        return None
    finally:
        runtime_policy.span(label, started, perf_counter())


def gated_proposal(state, position, label, *args):
    """Measure inference separately from the admission wait."""
    from voice_studio.overlap_schedule import admit
    if admit(state, position, label):
        return _observe(label, *args)
    return None


def submit_proposals(stack, samples, state, sampling):
    """Own at most two short-lived CPU workers within the lifetime of the private JPEGs."""
    if samples is None or state["cancel"].is_set():
        return {}
    trial = runtime_policy.current_stream()
    mode = trial.option if trial else "both"
    tasks = {}
    if mode in ("ui", "both") and os.getenv("AG_DAG_UI") == "1":
        from voice_studio.vision.scene.early_ui import prepare_ui
        tasks["earlyUi"] = (prepare_ui, samples, sampling)
    if mode in ("objects", "both") and os.getenv("AG_DAG_WINDOWS") == "1":
        from voice_studio.vision.scene.window_inference import prepare_windows
        tasks["earlyObjects"] = (prepare_windows, samples, state, sampling)
    if not tasks:
        return {}
    check_cancelled()
    pool = stack.enter_context(ThreadPoolExecutor(max_workers=len(tasks), thread_name_prefix="proposals"))
    return {key: submit_with_context(pool, gated_proposal, state, i, key, *args)
            for i, (key, args) in enumerate(tasks.items())}


def attach_ready(request, pending):
    """Hand off validated proposals only after the final plan confirms pixel reuse."""
    for name, future in pending.items():
        check_cancelled()
        value = future.result()
        if value is not None:
            request[name] = value
            trial = runtime_policy.current_stream()
            if trial:
                trial.applied.add(name)


class ScreenLane:
    """Run stateful UI observations strictly in order, retaining at most two image references."""

    def __init__(self, worker, outlines=None):
        """Each ordered consumer owns distinct state but shares the same immutable pixels."""
        self.worker = worker
        self.outlines = outlines
        self.pending = deque()
        self.regions = deque()

    def submit(self, activity, screens, image, path, sample, objects):
        """Enforce backpressure and propagate any earlier failure before adding new work."""
        if len(self.pending) >= 2:
            self._join_first()
        if self.outlines is not None:
            task = None
            if not sample.get("changeOnly"):
                task = submit_with_context(self.outlines, activity.add, image, sample)
            self.regions.append(task)
            activity = None
        future = submit_with_context(self.worker, self.observe, activity, screens, image, path, sample, objects)
        self.pending.append(future)

    @staticmethod
    def observe(activity, screens, image, path, sample, objects):
        """Consume only image and initial object observations; no mutable tracking is shared."""
        if activity is not None and not sample.get("changeOnly"):
            activity.add(image, sample)
        if sample["ocr"]:
            screens.sample(image, path, sample, objects)

    def _join_first(self):
        """Release both consumers of one frame before admitting a new one."""
        self.pending.popleft().result()
        if self.regions:
            task = self.regions.popleft()
            if task is not None:
                task.result()

    def finish(self):
        """Join before confirming object identities or merging UI information."""
        while self.pending:
            self._join_first()


def admit_screen_lane():
    """Recheck the parent upload budget before sending a scheduling hint to its child."""
    from voice_studio.media_dispatch import container_scene_admitted
    from voice_studio.model_manager import MANAGER

    if not container_scene_admitted() or "AG_DAG_UI_LANE" in os.environ:
        return False
    plan = MANAGER.plan()
    return plan.overlap and plan.threads >= 12 and plan.resident_mib >= 4096


@contextmanager
def ui_lane(admitted=False):
    """Split UI from detection only on admitted multi-core machines."""
    from voice_studio.vision.scene.worker_scope import graphic_preparation_parallel
    enabled = os.getenv("AG_DAG_UI_LANE", "1" if admitted else "0") == "1"
    if not enabled or os.getenv("VOICE_VIDEO_PARALLEL") == "0" or not graphic_preparation_parallel():
        yield None
        return
    with ExitStack() as stack:
        worker = stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="screen-ordered"))
        outlines = None
        if os.getenv("AG_DAG_OUTLINES") == "1":
            from voice_studio.model_manager import MANAGER
            plan = MANAGER.plan()
            if plan.threads >= 12 and plan.overlap and plan.resident_mib >= 3072:
                outlines = stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="outlines"))
                event("overlap_outlines", depth=2)
        event("scene_screen_lane", depth=2, automatic=admitted)
        yield ScreenLane(worker, outlines)
