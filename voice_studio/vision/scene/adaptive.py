"""Select NanoDet work before batching, keeping the scene clock and OCR intact."""

from collections import Counter, deque
import os
from time import perf_counter

import cv2

from voice_studio import inference_pilot
from voice_studio.mod_runtime import is_replacement
from voice_studio.vision import frame_batch
from voice_studio.vision.scene_sampling import MIN_OBJECT_CHECKS


MAX_PAIR_MS = 1500
MAX_CHECK_MS = 2000
MAX_JPEG_BYTES = 8 * 1024 * 1024


def scene_reuse_enabled():
    """Keep exact work elimination opt-out and local to the pilot."""
    return inference_pilot.enabled() and os.getenv("AG_MEDIA_SCENE_REUSE", "1") == "1"


def _exact_repeats(folder, samples):
    """Defer speculative NanoDet work when a recent JPEG in this shot is byte-identical.

    This is a prefetch hint only. The foreground still checks every view and
    threshold, so an evicted entry or a new sector takes the normal model path.
    """
    recent = deque(maxlen=4)
    shot = None
    repeats = {}
    for index, sample in enumerate(samples):
        if sample["shot"] != shot:
            recent.clear()
            shot = sample["shot"]
        if not sample.get("objects") or sample.get("supplementalOnly"):
            continue
        path = folder / f"{index:04}.jpg"
        try:
            size = path.stat().st_size
            if not 0 < size <= MAX_JPEG_BYTES:
                continue
            for old_size, old_path in reversed(recent):
                if old_size == size and _same_jpeg(path, old_path):
                    repeats[index] = "repeat"
                    break
            recent.append((size, path))
        except OSError:
            # Do not infer anything from missing input. The normal decoder owns its status.
            continue
    return repeats


def _same_jpeg(path, previous):
    """Stop at the first mismatch without retaining whole compressed frames."""
    with path.open("rb") as current, previous.open("rb") as reference:
        while True:
            block = current.read(65536)
            if block != reference.read(65536):
                return False
            if not block:
                return True


def _candidate(path, previous, quiet):
    """Use byte equality for repeats. Similar size only invites a later pixel check."""
    try:
        size = path.stat().st_size
        before = previous.stat().st_size
        if not (0 < size <= MAX_JPEG_BYTES and 0 < before <= MAX_JPEG_BYTES):
            return None
        if size == before and _same_jpeg(path, previous):
            return "repeat"
        if quiet and abs(size - before) * 100 <= before * 2:
            return "inspect"
    except OSError:
        # Keep standard decoding and error handling for missing or unreadable inputs.
        return None
    return None


def _protected(sample):
    """Keep calibration, tracked faces and all targeted change observations."""
    if sample.get("phase") or sample.get("sectors") or sample.get("anchor") or sample.get("faces"):
        return True
    for key, value in sample.items():
        if value and key.startswith(("change", "transient")):
            return True
    return False


def _candidates(folder, samples, quiet):
    """Look only at adjacent object observations, stopping at both edges of each shot."""
    counts = Counter(row["shot"] for row in samples if row.get("objects"))
    remaining = counts.copy()
    selected = {}
    previous = None
    for index, row in enumerate(samples):
        if not row.get("objects") or row.get("supplementalOnly"):
            previous = None
            continue
        shot = row["shot"]
        remaining[shot] -= 1
        left = previous
        previous = None if row.get("sectors") else index
        if left is None or samples[left]["shot"] != shot or not remaining[shot] or _protected(row):
            continue
        elapsed = row["timeMs"] - samples[left]["timeMs"]
        if not 0 < elapsed < MAX_PAIR_MS:
            continue
        choice = _candidate(folder / f"{index:04}.jpg", folder / f"{left:04}.jpg",
                            quiet and counts[shot] > MIN_OBJECT_CHECKS)
        if choice == "inspect":
            # Never thin an already sparse timeline or assume a later observation
            # exists beyond supplemental frames, a cut or a broken clock.
            if index + 1 >= len(samples):
                continue
            right = samples[index + 1]
            if not right.get("objects") or right.get("supplementalOnly") or right["shot"] != shot:
                continue
            span = right["timeMs"] - samples[left]["timeMs"]
            if not elapsed < span <= MAX_CHECK_MS:
                continue
        if choice:
            selected[index] = choice
    return selected, counts


def _exposure_only(previous, image):
    """Accept only a uniform shift of one or two levels in all BGR bytes."""
    if previous is None or image is None or previous.shape != image.shape:
        return False
    offset = int(image[0, 0, 0]) - int(previous[0, 0, 0])
    if not 0 < abs(offset) <= 2:
        return False
    # Saturating uint8 subtraction would hide edits near black and white.
    # Compare strips to bound the signed scratch space on large desktop captures.
    for top in range(0, image.shape[0], 64):
        rows = slice(top, top + 64)
        delta = cv2.subtract(image[rows], previous[rows], dtype=cv2.CV_16S)
        low, high, _, _ = cv2.minMaxLoc(delta.reshape(-1))
        if low != offset or high != offset:
            return False
    return True


def _selected_frames(folder, request, detector, tiled_shots, track_objects, quiet, exact):
    """Defer redundant prefetches and consult decoded pixels before omitting any check."""
    samples = request["samples"]
    if exact:
        candidates = _exact_repeats(folder, samples)
        counts = Counter()  # No observations can be dropped in exact mode.
        if candidates:
            detector.enable_primary_history()
    else:
        candidates, counts = _candidates(folder, samples, quiet)
    scheduled = list(samples)
    for index in candidates:
        scheduled[index] = dict(samples[index], objects=False)
    if exact and os.getenv("AG_MEDIA_TEMPORAL") == "record-lab":
        from voice_studio.vision.nano_replay import capture
        capture(folder, samples, tiled_shots, track_objects)
    route = None
    if exact and os.getenv("AG_MEDIA_TEMPORAL") in ("shadow", "features", "windows", "metal"):
        from voice_studio.vision.temporal_nano import eligible, open_route
        started = perf_counter()
        route = open_route(detector, track_objects)
        inference_pilot.event("temporal_setup", elapsed_ms=round((perf_counter()-started)*1000, 3))
        if route and route.mode != "shadow":
            # Defer these views to the ordered consumer. Defer no OCR or tracking observations.
            for index, sample in enumerate(samples):
                if eligible(sample, tiled_shots):
                    scheduled[index] = dict(sample, objects=False)
    lane = detector
    width = frame_batch.batch_width() if route and route.mode == "metal" else 1
    if width > 1:
        try:
            lane = detector.fork()
        except (cv2.error, ValueError, OSError):
            # The synchronous path can still use the original OpenCV detector.
            route.counts["fork_failed"] += 1
    stream = frame_batch.scene_samples(folder, dict(request, samples=scheduled), lane, tiled_shots, track_objects)
    if lane is not detector:
        from voice_studio.vision.nano_queue import pipeline
        stream = pipeline(stream, samples, tiled_shots, lane, detector, route, width)
    repeats = skipped = 0
    previous = None
    for index, scheduled_row, path, image, wait in stream:
        row = samples[index]
        choice = candidates.get(index)
        if choice == "repeat":
            # The normal detector validates resized pixels and settings on every
            # cache hit. A sector or a retry can evict the view, so allow a miss.
            repeats += 1
        elif choice == "inspect" and counts[row["shot"]] > MIN_OBJECT_CHECKS:
            if _exposure_only(previous, image):
                counts[row["shot"]] -= 1
                skipped += 1
                row = scheduled_row
        # A skipped observation cannot serve as evidence for another omission.
        previous = image if quiet and row.get("objects") else None
        if lane is detector and route and not route.disabled:
            if image is None or not eligible(row, tiled_shots):
                route.boundary()
            else:
                started = perf_counter()
                route.prepare(detector, image, row)
                wait += perf_counter() - started
        try:
            yield index, row, path, image, wait
        finally:
            if route and route.mode != "shadow":
                detector.prepared = []
    if route:
        route.report()
    inference_pilot.event("scene_adaptive_frames", mode="quiet" if quiet else "exact",
                          deferred=len(candidates), repeats=repeats, skipped=skipped)


def scene_samples(folder, request, detector, tiled_shots, track_objects):
    """Select work only for the built-in detector in an isolated pilot process."""
    mode = os.getenv("AG_MEDIA_ADAPTIVE_FRAMES", "exact")
    enabled = mode in ("exact", "quiet", "peaks") and inference_pilot.enabled() and getattr(detector, "reuse_views", False)
    if not enabled or is_replacement("vision.objects", "builtin.nanodet"):
        yield from frame_batch.scene_samples(folder, request, detector, tiled_shots, track_objects)
        return
    features = request.get("pilotFeatures") or {}
    quiet = mode == "quiet" and not track_objects and not features.get("trafficSignalRecovery")
    # Exact deferral never removes an observation, even in dense or calibrated modes.
    exact = not quiet and scene_reuse_enabled()
    if not exact:
        dense = tiled_shots or request.get("objectSampling") == "every-third"
        if dense or (not quiet and frame_batch.batch_width() == 1):
            yield from frame_batch.scene_samples(folder, request, detector, tiled_shots, track_objects)
            return
    yield from _selected_frames(folder, request, detector, tiled_shots, track_objects, quiet, exact)
