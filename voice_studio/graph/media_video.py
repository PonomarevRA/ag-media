"""Bounded local frame and audio reads over immutable Studio snapshots."""

from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from math import ceil, isfinite, isqrt
from pathlib import Path
from time import perf_counter

from voice_paths import temporary_directory
from voice_studio.graph.media_attention import attention_map
from voice_studio.graph.media_graph_frame import FRAME_SLOT, image_dimensions
from voice_studio.graph.media_graph_interval import validate_interval
from voice_studio.graph.media_graph_store import checked_source
from voice_studio.graph.media_recheck import decode_crops, recheck_region, validate_region
from voice_studio.graph.media_recheck_audio import RATE, aligned_pcm, as_wav

MAX_BYTES = 16 * 1024 * 1024
MAX_FRAMES = 32


def analysis_budget(duration_ms, *, fps=1, selection="uniform", frame_count=4,
                    max_side=768, modalities=None):
    """Estimate a request without opening files. Report oversized batches, never downsample silently."""
    modes = ["frames"] if modalities is None else modalities
    if modes not in (["frames"], ["audio"], ["frames", "audio"], ["audio", "frames"]):
        raise ValueError("Choose frames, audio or both.")
    if type(duration_ms) is not int or not 1 <= duration_ms <= 60000:
        raise ValueError("Expected 1–60000 ms.")
    if type(max_side) is not int or not 64 <= max_side <= 1280:
        raise ValueError("max_side must be 64–1280 pixels.")
    if type(fps) not in (float, int) or not 0 < fps <= 60 or not isfinite(fps):
        raise ValueError("Expected 0 < fps <= 60.")
    if selection not in ("uniform", "adaptive") or type(frame_count) is not int or not 1 <= frame_count <= MAX_FRAMES:
        raise ValueError("Use uniform or adaptive with a frame budget of 1–32.")
    count = 0
    if "frames" in modes:
        count = (ceil(Fraction(str(fps)) * duration_ms / 1000)
                 if selection == "uniform" else min(duration_ms, frame_count))
    audio_ms = duration_ms if "audio" in modes else 0
    safe_side = min(max_side, isqrt((MAX_BYTES - audio_ms * 32) // (4 * max(1, count))))
    return {"selection": selection, "modalities": modes, "requestedFrames": count,
            "suggestedMaxSide": safe_side if 0 < count <= MAX_FRAMES else None,
            "fps": fps if selection == "uniform" and count else None,
            "maxSide": max_side, "pixelUpperBound": count * max_side ** 2,
            "audioPcmBytes": audio_ms * (RATE // 1000) * 2,
            "maxBinaryBytes": MAX_BYTES, "maxFrames": MAX_FRAMES,
            "withinTimeAndFrameLimits": count <= MAX_FRAMES and audio_ms <= 10000}


def frame_plan(store, snapshot_id, start_ms, end_ms, budget, focus):
    """Choose saved events or a fixed-rate schedule, independently of decoder frame availability."""
    count = budget["requestedFrames"]
    if not count:
        return []
    if budget["selection"] == "adaptive":
        return attention_map(store, snapshot_id, start_ms, end_ms, count, focus)["samples"]
    if focus:
        raise ValueError("Focus requires adaptive selection.")
    step = 1000 / Fraction(str(budget["fps"]))
    return [{"atMs": start_ms + int(index * step), "reasons": ["uniform"]} for index in range(count)]


def decode_images(source, plan, start_ms, end_ms, region, max_side):
    """Link unique native frames to all matching requests and bound bytes before loading PNGs."""
    if not plan:
        return [], []
    times = [entry["atMs"] for entry in plan]
    rounded = {entry["atMs"] for entry in plan if entry.get("nodeIds") and entry["atMs"] > start_ms}
    with temporary_directory(prefix="media-video-") as folder:
        frames, paths = decode_crops(source, Path(folder), times, end_ms, region, max_side=max_side,
                                     rounded_times=rounded)
        if sum(path.stat().st_size for path in paths) > MAX_BYTES:
            raise ValueError("Reduce max_side or request fewer frames to fit 16 MiB.")
        images = [path.read_bytes() for path in paths]
    for frame, image in zip(frames, images, strict=True):
        frame["width"], frame["height"] = image_dimensions(image)
    return frames, images


def recheck_candidate(store, details):
    """Recheck at most one ambiguous detection, keeping all reads in the bundle's time and crop."""
    suspect = {"object_alias", "score-review", "brief-track", "transient-frame", "change-trigger"}
    for sample in details["plan"]:
        for area in sample.get("regions", []):
            if area["group"] != "objects" or not suspect.intersection(area["reasons"]):
                continue
            left, top, width, height = area["box"]
            x0, y0, span_x, span_y = details["region"] or [0, 0, 1, 1]
            if not (x0 <= left and y0 <= top and left + width <= x0 + span_x and top + height <= y0 + span_y):
                continue
            x1, y1 = max(x0, left - width * .15), max(y0, top - height * .15)
            x2, y2 = min(x0 + span_x, left + width * 1.15), min(y0 + span_y, top + height * 1.15)
            window = details["startMs"], details["endMs"]
            result, _ = recheck_region(store, details["snapshotId"], sample["atMs"],
                                       [x1, y1, x2 - x1, y2 - y1], mode="objects", window=window)
            return {"status": result["review"]["objects"]["status"], "candidate": area,
                    "imagesIncluded": False, "result": result}
    return {"status": "no-candidate"}


def _decode_streams(source, plan, start_ms, end_ms, region, max_side, stream):
    """Use a spare decoder for audio only when both streams are requested.

    The caller owns one slot. Never wait for a second slot while holding the first,
    and join the audio worker before either slot is returned on video failure.
    """
    duration = end_ms - start_ms
    if plan and stream is not None and FRAME_SLOT.acquire(blocking=False):
        try:
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="media-pcm") as worker:
                audio = worker.submit(aligned_pcm, source, stream, start_ms, duration)
                frames, images = decode_images(source, plan, start_ms, end_ms, region, max_side)
                return frames, images, audio.result()
        finally:
            FRAME_SLOT.release()
    frames, images = decode_images(source, plan, start_ms, end_ms, region, max_side)
    pcm = aligned_pcm(source, stream, start_ms, duration) if stream is not None else None
    return frames, images, pcm


def read_media(store, snapshot_id, start_ms, end_ms, *, fps=1, max_side=768, modalities=None,
               selection="uniform", frame_count=4, focus=None, region=None, track_id=None):
    """Return metadata, chronological PNGs and optional aligned WAV from one source [start,end) in ms."""
    started = perf_counter()
    with store.database(snapshot_id) as database:
        manifest = store.manifest(database)
    validate_interval(manifest, start_ms, end_ms)
    duration = end_ms - start_ms
    budget = analysis_budget(duration, fps=fps, selection=selection, frame_count=frame_count,
                             max_side=max_side, modalities=modalities)
    if not budget["withinTimeAndFrameLimits"]:
        raise ValueError("Split the request into at most 32 frames and 10 seconds of audio per read.")
    if region is not None:
        validate_region(region)
    if "frames" not in budget["modalities"] and (region is not None or focus):
        raise ValueError("Regions and focus require frames.")
    if budget["requestedFrames"] and manifest["kind"] != "video":
        raise ValueError("No video track.")
    plan = frame_plan(store, snapshot_id, start_ms, end_ms, budget, focus)
    stream = None
    if "audio" in budget["modalities"]:
        _, _, _, stream = store.audio_context(snapshot_id, start_ms, None, duration, track_id)
        if type(stream) is not int or stream < 0:
            raise ValueError("Missing indexed audio track.")
    elif track_id is not None:
        raise ValueError("track_id requires audio.")
    source = checked_source(manifest["source"])
    if not FRAME_SLOT.acquire(blocking=False):
        raise ValueError("Source decoder busy.")
    audio = audio_info = None
    try:
        frames, images, raw = _decode_streams(source, plan, start_ms, end_ms, region or [0, 0, 1, 1],
                                              max_side, stream)
        if stream is not None:
            size = budget["audioPcmBytes"]
            pcm = raw[:size]
            if not pcm:
                raise ValueError("No audio samples in requested interval.")
            audio = as_wav(pcm.ljust(size, b"\0"))
            audio_info = {"streamIndex": stream, "sampleRateHz": RATE, "startMs": start_ms,
                          "tailPaddingSamples": (size - len(pcm)) // 2}
    finally:
        FRAME_SLOT.release()
    checked_source(manifest["source"])
    total = sum(map(len, images)) + len(audio or b"")
    if total > MAX_BYTES:
        raise ValueError("Media exceeds 16 MiB. Reduce the frame count or resolution.")
    observed = {stamp for frame in frames for stamp in frame["requestedMs"]}
    missing = [sample["atMs"] for sample in plan if sample["atMs"] not in observed]
    return {"snapshotId": snapshot_id, "startMs": start_ms, "endMs": end_ms,
            "sourceSha256": manifest["source"]["sha256"], "budget": budget, "region": region,
            "plan": plan, "samples": frames, "unavailableMs": missing, "audio": audio_info,
            "binaryBytes": total, "elapsedMs": round((perf_counter() - started) * 1000, 2),
            "basis": "First native PTS at/after request; saved nodes allow 0.5 ms rounding within interval. "
                     "Plan boxes are full-frame xywh."}, images, audio
