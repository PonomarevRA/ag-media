"""Bound preprocessing, frame reuse and OCR budgets to one worker request."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import copy_context


@contextmanager
def recognition_scope(folder):
    """
    Hold the recognition policy and OCR caches while analyzing one sample folder.

    Yield the policy so the caller can read its final summary after the scope closes.
    """
    from voice_studio.vision.recognition_input_policy import recognition_input_run
    from voice_studio.vision.ocr_session import scene_sessions
    from voice_studio.vision.frame_pool import scene_frame_scope

    with recognition_input_run() as recognition, scene_sessions(), scene_frame_scope(folder):
        yield recognition


def graphic_preparation_parallel():
    """Leave native frame preparation serial when CPU or memory is constrained."""
    from voice_studio.core.media_resources import host_memory_mib, host_threads, pilot_resources

    limits = pilot_resources()
    threads = limits.threads if limits is not None else host_threads()
    memory_mib = limits.memory_mib if limits is not None else host_memory_mib()
    return threads >= 8 and memory_mib >= 8192


def analyze_with_budget(folder, request, cv2, analyze):
    """
    Run analyze on folder with the cv2 worker and request-specific OCR budget.

    Reserve at most a quarter for targeted crops and attach the final usage summary
    only if the request explicitly enabled the pilot.
    """
    from voice_studio.vision.frame_changes import MAX_RECOGNITION_REGIONS
    from voice_studio.vision.scene_ocr_reuse import scene_ocr_run

    pilot = request.get("ocrPilot")
    reserve = min(MAX_RECOGNITION_REGIONS, pilot["limit"] // 4) if pilot else 0
    with scene_ocr_run(pilot, reserve) as ocr:
        result = analyze(folder, request, cv2, ocr=ocr if pilot else None)
    if pilot:
        result["ocrPilot"] = {**pilot, "targetedReserve": reserve, **ocr.summary()}
    return result


def parallel_primary_ocr(request):
    """
    Respect the frozen request preference and the available overlap budget.
    """
    from voice_studio import inference_pilot
    parallel = bool((request.get("pilotFeatures") or {}).get("parallelPrimaryOcr"))
    if inference_pilot.enabled():
        from voice_studio.model_manager import MANAGER
        # Studio already defaults to parallel OCR. Never undo an explicit opt-out.
        parallel = parallel and MANAGER.plan().overlap
        inference_pilot.event("scene_primary_ocr", parallel=parallel)
    return parallel


@contextmanager
def primary_worker(folder, request, cv2, prepare, allow_graphics):
    """
    Schedule prepare for the samples in folder with the caller's cv2 and context.

    Yield the future, its single-thread pool and optional graphics prefetch for
    request. Start prefetch only for scroll inputs when allow_graphics permits it.
    """
    context = copy_context()
    from voice_studio.vision.scene_prefetch import graphic_prefetch

    allow_ui = bool(request.get("scrollInputs")) and allow_graphics()
    with (ThreadPoolExecutor(max_workers=1, thread_name_prefix="scene-primary-ocr") as pool,
          graphic_prefetch(allow_ui, request.get("earlyUi")) as graphics):
        primary = pool.submit(context.run, prepare, folder, request["samples"], cv2)
        yield primary, pool, graphics
