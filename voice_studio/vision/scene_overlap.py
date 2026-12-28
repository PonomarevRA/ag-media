"""Start scene inference from prepared face geometry, validating every input before use."""
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from contextvars import ContextVar
from copy import deepcopy
import os
from pathlib import Path
from threading import Lock
from time import perf_counter

from voice_studio.core.analysis_cancel import AnalysisCancelled, CANCELLATION, analysis_cancellation, check_cancelled
from voice_studio.core.analysis_stages import ignore_progress
from voice_studio.inference_pilot import event
from voice_studio.mod_runtime import submit_with_context
from voice_studio.vision.geometry_reuse import identity
from voice_studio.vision.scene.early_decode import prepare_samples, window_shots
from voice_studio.vision.video_activity_chunks import STEP

SPECULATIVE = ContextVar("active_scene_lane", default=None)
_SLOT = Lock()


def scene_signature(view):
    """Discard identities, active-speaker scores and thumbnails that never enter scene inference."""
    timeline = view.get("timeline") or {}
    boxes = [[hit[1:5] for hit in row] for row in timeline.get("frames", [])]
    starts = [shot["startMs"] for shot in (view.get("editorTimeline") or {}).get("shots", [])]
    return timeline.get("stepMs", STEP), boxes, starts


def prepared_view(state):
    """Reproduce ActivityTimeline core ranges and real shot cuts without scoring speech."""
    if state is None:
        return {}
    for task in state["tasks"]:
        try:
            task.result()
        except AnalysisCancelled:
            # A different final window layout can retire the local preload.
            # Preserve upload cancellation, falling back only for a local miss.
            check_cancelled()
            if state["cancel"].is_set():
                return None
            raise
    windows = state["plan"]
    workers = state["workers"]
    rows = [[] for _ in range((windows[-1][1] + STEP - 1) // STEP)]
    shots = []
    for index, (start, end, offset, _) in enumerate(windows):
        window = workers[index % len(workers)].scene_masks.get(offset)
        if not window:
            event("scene_mask_miss", index=index, expected=len(windows),
                  ready=sum(len(worker.scene_masks) for worker in workers))
            return None
        local = window["timeline"]["frames"]
        first = (start - offset) // STEP
        count = (end - start + STEP - 1) // STEP
        for i, row in enumerate(local[first:first + count], start // STEP):
            rows[i] = row
        shots.extend(window_shots(window, start, end, offset))
    return {"timeline": {"frames": rows, "stepMs": STEP}, "editorTimeline": {"shots": shots}}


def start_scene(stack, source, work, formats, sampling, faces, scan, mosaic, preview):
    """Admit only a single full worker after the ordinary shared scan has been scheduled."""
    from voice_studio.vision.early_activity import CURRENT
    from voice_studio.vision.video_scene import ScanCancellation

    state = CURRENT.get() if faces else None
    if faces and (not state or not hasattr(state["workers"][0], "scene_masks")):
        return None
    if scan is ignore_progress or not _SLOT.acquire(False):
        return None
    stack.callback(_SLOT.release)
    parent, connection = CANCELLATION.get() or (None, None)
    job = EarlyScene(formats, work, ScanCancellation(parent))
    pool = stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="full-scene"))
    # ExitStack normally joins the new lane before the face preload scope. Stop
    # that producer first on early exit so speech failures cannot strand the join.
    if state is not None:
        stack.callback(state["cancel"].set)
        stack.callback(state["done"].set)
    stack.callback(job.cancel.set)
    job.future = submit_with_context(pool, job.run, source, sampling, state, scan, mosaic, preview, connection)
    if state is not None:
        state["scene_requested"] = True
    return job


class EarlyScene:
    """Own unpublished results and replay them only from the caller's normal cache operation."""

    def __init__(self, formats, work, cancel):
        """Keep raw video out of the result, caching only bounded predictions and file paths."""
        self.formats, self.work, self.cancel = formats, work, cancel
        self.starts = self.signature = self.source_id = None
        self.started = self.finished = self.speech_start = self.speech_end = None
        self.mosaics = []
        self.preview = None
        self.confirmed = False
        self.samples = None
        self.proposals = {}

    def capture(self, index, path, markdown=None):
        """Keep mosaic ownership private until validation and normal cache publication."""
        target = self.work / f"early-scroll-{index}.png"
        Path(path).replace(target)
        self.mosaics.append((index, target, markdown))

    def keep_preview(self, value):
        """Delay the preview until visual inputs have been validated."""
        self.preview = value

    def run(self, source, sampling, state, scan, mosaic, preview, connection):
        """
        Stage source pixels from scan while masks arrive, then run full inference.

        Apply sampling only on the admitted lane. Keep mosaic and preview private until
        the caller confirms state against the final timeline. Respect connection cancellation.
        """
        from voice_studio.vision.video_scene import review_scene
        from voice_studio import runtime_policy

        with analysis_cancellation(self.cancel, connection=connection), ExitStack() as stack:
            video = source.result() if isinstance(source, Future) else source
            early = state is not None and os.getenv("AG_DAG_EARLY") == "1"
            if early:
                self.source_id = identity(video)
                prepared = deepcopy(scan())
                check_cancelled()
                if prepared is None:
                    return None
                self.samples = prepare_samples(stack, state, video, self.formats, sampling, prepared[0])
                from voice_studio.vision.scene.streaming import submit_proposals
                self.proposals = submit_proposals(stack, self.samples, state, sampling)
            event("scene_wait_masks")
            view = prepared_view(state)
            event("scene_masks_ready", complete=view is not None)
            check_cancelled()
            if early and self.samples and "earlyUi" in self.proposals and os.getenv("AG_DAG_BALANCE") == "1":
                # Bound speculative UI by face readiness, even if it was admitted late.
                (self.samples.folder / ".ui-complete").touch()
            if view is None:
                event("scene_overlap_skip", reason="missing-window")
                return None
            if not early:
                prepared = deepcopy(scan())
            check_cancelled()
            if prepared is None:
                return None
            if early and self.source_id != identity(video):
                event("scene_overlap_skip", reason="source-changed")
                return None
            self.source_id = identity(video)
            self.signature = scene_signature(view)
            runtime_policy.used("scene")
            token = SPECULATIVE.set(self)
            event("scene_overlap_started", masks=state is not None)
            self.started = perf_counter()
            try:
                return review_scene(video, self.work, self.formats, view, object_sampling=sampling,
                                    publish_mosaic=self.capture if mosaic else None,
                                    publish_preview=self.keep_preview if preview else ignore_progress,
                                    prepared_scan=lambda: prepared)
            finally:
                self.finished = perf_counter()
                SPECULATIVE.reset(token)
                runtime_policy.span("full_scene", self.started, self.finished)

    def matches(self, video, view):
        """Require the same source, all frame boxes and all shot boundaries."""
        return (self.source_id is not None and self.source_id == identity(video)
                and self.signature == scene_signature(view))

    def confirm(self, video, view):
        """Start geometry only after the foreground Light-ASD and final input check."""
        from voice_studio.compute_schedule import scene_ready
        if not self.confirmed and self.starts is not None and self.matches(video, view):
            scene_ready(self.formats, self.starts, view)
            self.confirmed = True

    def consume(self, video, view, emit, mosaic, preview):
        """Join the prediction at the cache miss. Retry regular analysis on a mismatch."""
        from voice_studio import runtime_policy
        self.confirm(video, view)
        try:
            result = self.future.result()
        except (BrokenPipeError, ConnectionResetError, AnalysisCancelled):
            raise
        except Exception as exc:
            event("scene_overlap_skip", reason=type(exc).__name__)
            runtime_policy.reject("scene", "worker")
            return None
        check_cancelled()
        if result is None:
            return None
        from voice_studio.graph.media_stage_cache import usable_scene
        complete = isinstance(result, dict) and usable_scene(result)
        accepted = complete and self.matches(video, view)
        elapsed = round((self.finished - self.started) * 1000)
        overlap = min(self.finished, self.speech_end) - max(self.started, self.speech_start)
        event("scene_overlap", accepted=accepted, scene_ms=elapsed,
              speech_ms=round((self.speech_end - self.speech_start)*1000),
              overlap_ms=max(0, round(overlap*1000)))
        if not accepted:
            runtime_policy.reject("scene", "mismatch" if complete else "worker")
            return None
        self.confirm(video, view)
        emit({"stage": "scene", "state": "running"})
        if preview and self.preview:
            preview(self.preview)
        for index, path, markdown in self.mosaics:
            url = mosaic(index, path, markdown)
            if url:
                result["interfaceScrolls"][index]["previewUrl"] = url
        emit({"stage": "scene", "state": "done", "elapsedMs": elapsed})
        return result
