"""Bound the lifetime of independent vision computations to one ordered stream."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import os
from threading import local
from time import perf_counter

import cv2

from voice_studio import inference_pilot
from voice_studio.vision.frame_pool import bind_frames, frame_reader
from voice_studio.mod_runtime import is_replacement


def batch_width():
    """Defer hardware selection to the manager, leaving Studio controls untouched."""
    if not inference_pilot.enabled():
        return 1
    from voice_studio.model_manager import MANAGER
    return MANAGER.plan().vision_batch


def _route(sample, request, tiled_shots, track_objects):
    """
    Select the same sectors and proposal threshold for scalar and batched restoration.
    """
    from voice_studio.vision.scene_objects import TRACKING_PROPOSAL_SCORE, PROPOSAL_SCORE

    sectors = sample["sectors"] or sample["shot"] in tiled_shots
    anchor = sample["sectors"] and request["objectSampling"] == "small-detail"
    threshold = TRACKING_PROPOSAL_SCORE if track_objects and not anchor else PROPOSAL_SCORE
    return sectors, threshold


def scene_samples(folder, request, detector, tiled_shots, track_objects):
    """Prepare independent detector views while keeping retries and tracking in source order."""
    read = frame_reader()
    width = batch_width() if detector is not None else 1
    samples = request["samples"]
    pico = getattr(detector, "picodet", False) is True
    if width > 1 and not pico and is_replacement("vision.objects", "builtin.nanodet"):
        width = 1
    early = {}
    if detector is not None and not pico and request.get("earlyObjects"):
        from voice_studio.vision.scene.window_inference import read_results, restore_views
        early = read_results(request, detector, track_objects)
    if width == 1 or sum(bool(s.get("objects")) for s in samples) < 2:
        reused = 0
        for index, sample in enumerate(samples):
            if sample.get("supplementalOnly"):
                continue
            path = folder / f"{index:04}.jpg"
            image = read(path, cv2) if path.is_file() else None
            cached = None
            if early and image is not None and sample["objects"]:
                sectors, threshold = _route(sample, request, tiled_shots, track_objects)
                cached = restore_views(early, sample, image, sectors, threshold)
            if cached:
                reused += 1
                detector.model_runs += len(cached)
                detector.prepared = cached
            try:
                yield index, sample, path, image, 0
            finally:
                # A repeat can bypass consumption. Never carry prepared views across frames.
                if cached is not None:
                    detector.prepared = []
        if request.get("earlyObjects"):
            inference_pilot.event("scene_window_reuse", available=len(early), reused=reused, serial=True)
        return

    from voice_studio.vision.nano_tensor import NanoTensor, tensor_width
    width = min(width, len(samples))
    plan = getattr(detector, "graph", None)
    size = plan.width if plan and plan.width <= width else tensor_width(width)
    # PicoDet uses independent OpenCV nets in the existing bounded worker pool.
    # Only NanoDet can use the compiled tensor graph or the temporal Metal lane.
    if pico:
        size = 1
    state = local()
    lane = None
    workers = depth = width
    from voice_studio.vision.nano_endpoint import MODES
    if not pico and os.getenv("AG_MEDIA_TEMPORAL") in ("full-auto", "full-gpu", *MODES):
        from voice_studio.vision.nano_dispatch import open_lane, finish_lane
        count = sum(bool(s.get("objects")) and not s.get("supplementalOnly") for s in samples)
        capacity = min(width * 2, 8)
        lane = open_lane(detector, width, capacity, count)
        if lane is not None:
            # One command producer owns the reusable tensor. Decode workers are private to it.
            workers, depth, size = 1, 2, capacity

    @bind_frames
    def prepare(group):
        """Decode each frame once. Never share mutable OpenCV buffers across threads."""
        entries = []
        for index, sample, path in group:
            image = read(path, cv2) if path.is_file() else None
            if image is None or not sample["objects"]:
                entries.append((image, False, None))
                continue
            sectors, threshold = _route(sample, request, tiled_shots, track_objects)
            entries.append((image, sectors, threshold))

        # Scalar groups own one JPEG. A miss must follow the original inference route.
        if early and size == 1 and lane is None:
            image, sectors, threshold = entries[0]
            if threshold is not None:
                cached = restore_views(early, group[0][1], image, sectors, threshold)
                if cached is not None:
                    return [(image, cached)], 0, 1

        prepared = [[] for _ in entries]
        calls = 0
        if any(threshold is not None for _, _, threshold in entries):
            try:
                if lane is not None:
                    before = lane.gpu.calls
                    prepared = lane(entries)
                    calls = lane.gpu.calls - before
                else:
                    if not hasattr(state, "detector"):
                        state.detector = detector.fork()
                        if size > 1:
                            state.tensor = NanoTensor(state.detector, size)
                    if size > 1:
                        before = state.tensor.calls
                        prepared = state.tensor.prepare(entries)
                        calls = state.tensor.calls - before
                    else:
                        prepared[0] = state.detector.prepare_views(*entries[0])
            except (cv2.error, ValueError, OSError):
                # The foreground detector retries under the normal stage error policy.
                pass
        return [(entry[0], views) for entry, views in zip(entries, prepared)], calls, 0

    views = calls = reused = 0
    queue = deque()
    with ExitStack() as stack:
        if lane is not None:
            stack.callback(finish_lane, lane)
        detector_name = "picodet" if pico else "nanodet"
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=workers, thread_name_prefix=detector_name))
        try:
            groups = iter(frame_groups(folder, samples, size))
            for _ in range(depth):
                group = next(groups, None)
                if group:
                    queue.append((group, pool.submit(prepare, group)))
            while queue:
                group, future = queue.popleft()
                start = perf_counter()
                results, count, hits = future.result()
                reused += hits
                wait = perf_counter() - start
                calls += count
                for (index, sample, path), (image, prepared) in zip(group, results):
                    detector.prepared = prepared
                    # Keep logical view counts comparable to scalar runs. Physical
                    # batched calls are reported separately in pilot telemetry.
                    detector.model_runs += len(prepared)
                    views += len(prepared)
                    yield index, sample, path, image, wait
                    wait = 0
                group = next(groups, None)
                if group:
                    queue.append((group, pool.submit(prepare, group)))
        finally:
            detector.prepared = []
            for _, future in queue:
                future.cancel()
    if request.get("earlyObjects"):
        inference_pilot.event("scene_window_reuse", available=len(early), reused=reused)
    inference_pilot.event(detector_name + "_batch", workers=width, prepared_views=views,
                          tensor_width=size, tensor_calls=calls)


def frame_groups(folder, samples, size):
    """Keep source indices stable across supplemental frames and partial tails."""
    group = []
    for index, sample in enumerate(samples):
        if not sample.get("supplementalOnly"):
            group.append((index, sample, folder / f"{index:04}.jpg"))
            if len(group) == size:
                yield group
                group = []
    if group:
        yield group
