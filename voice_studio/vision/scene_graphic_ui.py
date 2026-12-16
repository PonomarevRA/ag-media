"""Run bounded native UI detail analysis on promising video samples."""

from contextlib import nullcontext
from time import perf_counter

import cv2

from voice_studio.vision.frame_pool import read_frame
from voice_studio.vision.graphic_ui_details import (
    graphic_candidate, graphic_layout, graphic_ui_elements, measure_graphic_ui,
)
from voice_studio.vision.scene_ocr import pixel_view, recognize
from voice_studio.vision.scene_sampling import evenly_spaced
from voice_studio.vision.screen_repeated_tiles import read_tile_labels

MAX_FRAMES = 18
MAX_FULL_READS = 8
MAX_CAPTION_REGIONS = 6


def _caption_job(image, path, box, stamp):
    """Magnify light text without binarizing away the thin letters or underscores."""
    cropped, bounds = pixel_view(image, box)
    if min(cropped.shape[:2]) < 6:
        return None
    gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
    if cv2.mean(gray)[0] < 128:
        gray = cv2.bitwise_not(gray)
    pixels = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    if cv2.imwrite(str(path), pixels):
        return stamp, path, bounds, pixels.shape[1], pixels.shape[0]
    return None


def _choose_samples(samples, frame_paths, readings, counts=None):
    """Reserve slots for visible layout changes, then cover the remaining source interval."""
    candidates, changes = [], []
    prior = None
    for sample in samples:
        stamp = sample["timeMs"]
        if stamp not in frame_paths:
            continue
        path = frame_paths[stamp]
        lines = readings.get(stamp, ())
        if counts is not None and path in counts:
            count = graphic_layout(counts[path], lines)
        else:
            image = read_frame(path, cv2)
            count = graphic_candidate(image, lines) if image is not None else 0
        if not count:
            continue
        candidates.append(sample)
        signature = sample["shot"], count
        if signature != prior:
            changes.append(sample)
            prior = signature
    selection = evenly_spaced(changes, MAX_FRAMES // 2)
    covered = {row["sourceFrame"] for row in selection}
    selection.extend(evenly_spaced([row for row in candidates if row["sourceFrame"] not in covered],
                                  MAX_FRAMES - len(selection)))
    return sorted(selection, key=lambda row: row["sourceFrame"])


def prepare_scene_graphic_ui(folder, request, frame_paths, readings, decode, graphics=None):
    """Prepare lossless image regions without consuming OCR budget or mutating the scene."""
    started = perf_counter()
    inputs = request.get("scrollInputs")
    counts = graphics.finish() if graphics is not None else None
    selected = _choose_samples(request["samples"], frame_paths, readings, counts) if inputs else []
    if not selected:
        return None
    native = folder / "graphic-ui"
    native.mkdir()
    decode(inputs, native, selected, native=True, timeout=45)
    pending, tiles, captions = [], [], []
    full_reads = set()
    for index, sample in enumerate(selected):
        path = native / f"{index:04}.png"
        image = cv2.imread(str(path)) if path.is_file() else None
        if image is None:
            continue
        stamp = sample["timeMs"]
        lines = readings.get(stamp, ())
        frame_tiles, avatars = measure_graphic_ui(image, lines)
        pending.append((stamp, frame_tiles, avatars, lines))
        tiles.extend(frame_tiles)
        for number, (_, _, label_box, _) in enumerate(avatars[:MAX_CAPTION_REGIONS]):
            if job := _caption_job(image, native / f"caption-{index}-{number}.png", label_box, stamp):
                captions.append(job)
        signature = sample["shot"], len(frame_tiles)
        if avatars and signature not in full_reads and len(full_reads) < MAX_FULL_READS:
            full_reads.add(signature)
            height, width = image.shape[:2]
            captions.append((stamp, path, (0, 0, 1, 1), width, height))
    return native, len(selected), pending, tiles, captions, perf_counter() - started


def measure_scene_graphic_ui(folder, request, frame_paths, readings, interfaces, decode, *, ocr=None,
                             prepare=None):
    """Run OCR in scene order and attach freshly prepared visual evidence."""
    work = (prepare_scene_graphic_ui(folder, request, frame_paths, readings, decode)
            if prepare is None else prepare.result())
    if work is None:
        return {"status": "no-candidates", "frames": 0, "components": 0, "ocrCrops": 0}
    native, selected_count, pending, tiles, captions, prep_seconds = work
    started = perf_counter()
    with ocr.targeted() if ocr is not None else nullcontext():
        caption_reads, caption_statuses = recognize(captions, line_limit=28, compile_vision=False)
        statuses, jobs = read_tile_labels(tiles, native, retry_short=True)
    statuses.update({f"captions-{key}": state for key, state in caption_statuses.items()})
    components = frames = 0
    for stamp, entries, avatars, lines in pending:
        elements = graphic_ui_elements(entries, avatars, [*caption_reads.get(stamp, ()), *lines])
        if not elements:
            continue
        layout = {"box": [0, 0, 1, 1], "basis": "frame-layout", "panelType": "graphic-ui",
                  "detailBasis": "original-resolution", "connections": [], "elements": elements}
        interfaces.setdefault(stamp, []).append(layout)
        components += len(elements)
        frames += 1
    # Native OCR can fail without leaving a gap when Tesseract completed its fallback.
    incomplete = (caption_statuses.get("tesseract", caption_statuses.get("apple-vision", "ok")) != "ok"
                  or any(state != "ok" for key, state in statuses.items() if not key.startswith("captions-")))
    status = "partial" if len(pending) != selected_count or incomplete else "ok"
    return {"status": status, "frames": frames, "components": components, "ocrCrops": jobs + len(captions),
            "ocrStatuses": statuses, "elapsedMs": round(1000 * (prep_seconds + perf_counter() - started))}
