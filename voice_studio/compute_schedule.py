"""Schedule one bounded geometry pass when a scene publishes its verified frame clock."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from pathlib import Path
import os
from threading import BoundedSemaphore
from time import perf_counter

from voice_studio.core.analysis_cancel import AnalysisCancelled, check_cancelled
from voice_studio import flow_schedule, inference_pilot
from voice_studio.model_manager import MANAGER
from voice_studio.vision.geometry_reuse import geometry_input, MAX_CONTINUOUS_MS, identity

_CURRENT = ContextVar("studio_compute_job", default=None)
_CAPACITY = BoundedSemaphore(1)


def admit(plan):
    """Keep the normal serial route on small hosts and honor explicit opt-outs."""
    return (flow_schedule.enabled() and plan.overlap and plan.threads >= 10
            and plan.memory_mib >= 8192 and os.getenv("AG_MEDIA_GEOMETRY_OVERLAP", "1") == "1")


def geometry_width(plan, count):
    """Recheck pressure after ASR. Reserve CPU slots for scene, OCR and person analysis."""
    if not admit(plan) or plan.resident_mib < 2048:
        return 0
    # Allow one decoder and some native threading per lane during overlap.
    spare = max(1, (plan.threads - 8) // 3)
    return min(3, spare, plan.resident_mib // 2048, count)


@contextmanager
def schedule_upload(source, metadata, active, geometry, rhythm):
    """Drain speculative work before the parent releases any shared frame files."""
    job = None
    if active and metadata['durationMs'] <= MAX_CONTINUOUS_MS and admit(MANAGER.plan()):
        video = next((s for s in metadata.get('streams', ()) if s['kind'] == 'video'), {})
        job = GeometryJob(Path(source), geometry, rhythm, (video.get("width"), video.get("height")))
    token = _CURRENT.set(job)
    try:
        yield
    finally:
        _CURRENT.reset(token)
        if job is not None:
            job.close()


class GeometryJob:
    """One request owns all intermediate results. Only the final report can accept them."""

    def __init__(self, source, geometry, rhythm, size):
        """Bind the measurement to the original input and requested layers."""
        self.source = source
        self.geometry = geometry
        self.rhythm = rhythm
        self.size = size
        self.pool = self.future = None
        self.reserved = False

    def prepare(self, formats, starts, evidence):
        """Use immutable sample inputs so concurrent edits cannot change the worker plan."""
        from voice_studio.vision.geometry_track import build_samples, MAX_GROUPS

        path, clock = geometry_input(self.source, formats)
        # The original decoder also supplies a verified clock. Only the raw
        # transport needs a separate, validated shared frame store.
        if clock is None:
            return
        frames, native = clock
        cuts = set(starts)
        cuts.update(s["startMs"] for s in (evidence.get("editorTimeline") or {}).get("shots", ()))
        request, boundaries = build_samples(frames, native, 0, None, cuts, evidence.get("timeline") or {},
                                            MAX_GROUPS, self.geometry, self.rhythm, self.size)
        if not request:
            return
        from voice_studio.media_dispatch import geometry_limit, SCENE_MS, GEOMETRY_MS
        from voice_studio import runtime_policy
        plan = MANAGER.plan()
        count = len(request["samples"])
        normal = geometry_width(plan, count)
        width = normal
        # Leave short jobs alone when the scene still has time to hide geometry.
        # After the face masks are verified, the graph can reuse released CPU slots.
        if (normal == 2 and count >= 3 and plan.threads >= 14 and plan.resident_mib >= 8192
                and runtime_policy.elapsed_ms("scene") > SCENE_MS - GEOMETRY_MS
                and runtime_policy.enabled("wide")
                and "VOICE_GEOMETRY_WORKERS" not in os.environ):
            width = 3
        width = geometry_limit(width)
        if not width or not _CAPACITY.acquire(blocking=False):
            inference_pilot.event("scheduler_skip", reason="budget" if not width else "busy")
            return
        self.reserved = True
        try:
            self.signature = identity(path)
            if self.signature is None:
                self.close()
                return
            self.input_path = path
            self.clock = clock
            self.request = request
            self.boundaries = boundaries
            self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="scene-geometry")
            self.future = self.pool.submit(copy_context().run, self.measure, path, formats,
                                           {**request, "workerLimit": width})
        except BaseException:
            self.close()
            raise
        if width > normal:
            runtime_policy.used("wide")
        inference_pilot.event("scheduler_start", worker_limit=width, samples=len(request["samples"]))

    def measure(self, path, formats, request):
        """Run beside the owning scene under a separate single admission permit."""
        from voice_paths import temporary_directory
        from voice_studio.vision.geometry_track import measure_window_frames, scene_source_inputs

        check_cancelled()
        start = perf_counter()
        from voice_studio.runtime_policy import protected
        with protected("geometry"), temporary_directory() as folder:
            rows = measure_window_frames(scene_source_inputs(path, formats), Path(folder), request["samples"], request)
        return rows, round((perf_counter() - start) * 1000)

    def close(self):
        """Join a running child even if publication failed or the client disconnected."""
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None
        if self.reserved:
            self.reserved = False
            _CAPACITY.release()

    def consume(self, formats, cuts, timeline, budget, geometry, rhythm, size):
        """Compare the exact final sample ordinals, masks, shot boundaries and file identity."""
        from voice_studio.vision.geometry_track import build_samples

        start = perf_counter()
        rows, elapsed = self.future.result()
        check_cancelled()
        path, clock = geometry_input(self.source, formats)
        if not rows or path != self.input_path or clock != self.clock or identity(path) != self.signature:
            return None
        if [row["timeMs"] for row in rows] != [sample["timeMs"] for sample in self.request["samples"]]:
            inference_pilot.event("scheduler_incomplete", received=len(rows), expected=len(self.request["samples"]))
            return None
        request, boundaries = build_samples(*clock, 0, None, cuts, timeline, budget, geometry, rhythm, size)
        if request != self.request or boundaries != self.boundaries:
            return None
        inference_pilot.event("scheduler_join", compute_ms=elapsed,
                              wait_ms=round((perf_counter() - start)*1000), samples=len(rows))
        return rows, boundaries, elapsed


def scene_ready(formats, starts, evidence):
    """Start only once for the upload owning the current whole-clip scene."""
    job = _CURRENT.get()
    if job is None or job.future is not None:
        return
    try:
        job.prepare(formats, starts, evidence)
    except (AnalysisCancelled, BrokenPipeError, ConnectionResetError):
        raise
    except Exception as exc:
        inference_pilot.event("scheduler_skip", reason=type(exc).__name__)


def completed_geometry(source, formats, cuts, timeline, budget, geometry, rhythm, size):
    """Return no result on a failed prediction so the standard guarded pass can run."""
    job = _CURRENT.get()
    if not job or job.future is None or Path(source) != job.source:
        return None
    try:
        result = job.consume(formats, cuts, timeline, budget, geometry, rhythm, size)
        if result is None:
            inference_pilot.event("scheduler_miss", reason="final-plan")
        return result
    except (AnalysisCancelled, BrokenPipeError, ConnectionResetError):
        raise
    except Exception as exc:
        inference_pilot.event("scheduler_miss", reason=type(exc).__name__)
        return None
    finally:
        job.close()
