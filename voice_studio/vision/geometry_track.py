"""Measure optional scene geometry on bounded samples of the native video clock."""

from bisect import bisect_left
import json
import logging
from math import atan2, cos, degrees, hypot, radians, sin
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from voice_paths import temporary_directory
from voice_studio.core.analysis_stages import queued_stage_slot
from voice_studio.vision.scene_sampling import evenly_spaced, label_visible_faces
from voice_studio.vision.video_revolver import VISION, VISUAL_SLOT, run_worker
from voice_studio.vision.video_scene import decode_samples, merge_shot_cuts, scan_frames, scene_source_inputs

MAX_CONTINUOUS_MS = 120_000
WINDOW_MS = 8_000
MAX_WINDOWS = 12
MAX_GROUPS = 72
PAIR_SPACING_MS = 450
PAIR_GROUP_MS = 1_000
MIN_PAIR_MS = 100
MAX_GEOMETRY_FRAME_SIDE = 1440


def perspective_mode():
    """Select the comparison mode before entering the optional OpenCV/NumPy worker."""
    value = os.environ.get("VOICE_FRAME_PERSPECTIVE", "tracked")
    return value if value in {"legacy", "projective", "tracked"} else "tracked"


def analysis_windows(duration):
    """Use continuous coverage for short clips and distributed windows for long sources."""
    if duration <= MAX_CONTINUOUS_MS:
        return [(0, duration)]
    return [(start, start + WINDOW_MS) for start in
            (index * (duration - WINDOW_MS) // (MAX_WINDOWS - 1) for index in range(MAX_WINDOWS))]


def geometry_plan(frames, cuts, budget):
    """Keep the sampled endpoints of each pair in a single shot and within the frame budget."""
    boundaries = [0, *(index for index in sorted(cuts) if 0 < index < len(frames)), len(frames)]
    stamps = [stamp for _, stamp in frames]
    groups = []
    for start, stop in zip(boundaries, boundaries[1:]):
        first = start
        while first < stop:
            second = bisect_left(stamps, stamps[first] + PAIR_SPACING_MS, first + 1, stop)
            second = min(second, stop - 1)
            pair = (first,)
            if stamps[second] - stamps[first] >= MIN_PAIR_MS:
                pair = (first, second)
            groups.append(pair)
            first = bisect_left(stamps, stamps[first] + PAIR_GROUP_MS, second + 1, stop)
    plan = []
    for pair in evenly_spaced(groups, budget):
        for index in pair:
            row = {"sourceFrame": frames[index][0], "timeMs": stamps[index]}
            if len(pair) == 2 and index == pair[-1]:
                row["previousMs"] = stamps[pair[0]]
            plan.append(row)
    return plan


def analyze_window(source, formats, window, cuts, timeline, budget, geometry, rhythm, source_size):
    """Use the existing clock scanner and select exactly the frames it timestamped."""
    start, end = window
    with temporary_directory() as directory:
        folder = Path(directory)
        inputs = scene_source_inputs(source, formats, None if start == 0 and end is None else (start, end))
        frames, native = scan_frames(inputs, folder)
        editor_cuts = [{"startMs": stamp - start} for stamp in cuts if start < stamp < (end or float("inf"))]
        merged = merge_shot_cuts(frames, native, editor_cuts)
        plan = geometry_plan(frames, merged, budget)
        if not plan:
            return [], []
        # JPEG can erase soft card boundaries before the rhythm check can qualify them.
        encoding = {"lossless": True, "max_side": MAX_GEOMETRY_FRAME_SIDE} if geometry else {}
        decode_samples(inputs, folder, plan, timeout=120, **encoding)
        for row in plan:
            row["timeMs"] += start
            if "previousMs" in row:
                row["previousMs"] += start
        if geometry and timeline.get("frames"):
            label_visible_faces(plan, timeline)
        request = {"samples": plan, "geometry": geometry, "rhythm": rhythm,
                   "lossless": geometry, "sourceSize": source_size, "perspective": perspective_mode()}
        (folder / "geometry.json").write_text(json.dumps(request), encoding="utf-8")
        native_times = [frames[index][1] + start for index in merged if 0 < index < len(frames)]
        rows = run_worker("voice_studio.vision.geometry_track", [folder], [VISION], timeout=120)
        return rows, native_times


def measure_video_geometry(source, formats, duration, report, *, geometry, rhythm, emit, source_size=None):
    """Return separate layers with their actual analysis coverage and native times."""
    windows = analysis_windows(duration)
    evidence = report.get("videoEvidence") or {}
    timeline = evidence.get("timeline") or {}
    cuts = set((report.get("sceneEvidence") or {}).get("shotStartsMs") or ())
    cuts.update(row["startMs"] for row in (evidence.get("editorTimeline") or {}).get("shots", ())
                if type(row.get("startMs")) is int)
    cuts.update(row["startMs"] for row in report.get("shotColors") or () if type(row.get("startMs")) is int)
    rows = []
    coverage = []
    shot_starts = set()
    started = perf_counter()
    budget = MAX_GROUPS // len(windows)
    with queued_stage_slot(VISUAL_SLOT, emit, "geometry" if geometry else "rhythm", already_started=True):
        for window in windows:
            start, end = window
            try:
                decode_window = (0, None) if len(windows) == 1 else window
                measured, window_cuts = analyze_window(source, formats, decode_window, cuts,
                                                       timeline, budget, geometry, rhythm, source_size)
                shot_starts.update(window_cuts)
            except (OSError, ValueError, subprocess.SubprocessError):
                logging.getLogger(__name__).exception("Frame geometry analysis failed for %s ms", window)
                measured = []
            coverage.append({"startMs": start, "endMs": end, "status": "ok" if measured else "unavailable"})
            rows.extend(measured)
    elapsed = round((perf_counter() - started) * 1000)
    return report_layers(rows, coverage, elapsed, geometry, rhythm, shot_starts=sorted(shot_starts))


def report_layers(rows, coverage, elapsed, geometry, rhythm, *, shot_starts=()):
    """Keep storage and progressive updates independent for the two requested analyses."""
    status = "ok" if rows else "unavailable"
    if rows and any(window["status"] != "ok" for window in coverage):
        status = "partial"
    meta = {"status": status, "windows": coverage, "shotStartsMs": list(shot_starts), "elapsedMs": elapsed}
    layers = {}
    if geometry:
        layers["frameGeometry"] = {**meta, "samples": [
            {key: row[key] for key in ("timeMs", "edges", "vanishingPoints", "perspectiveFamilies",
                                       "corners", "guideLinks", "surfaces", "landscape", "roadBoundaries",
                                       "interfaceBlocks", "cameraMotion", "contrastGrid", "textureGrid")
             if key in row} for row in rows
        ]}
    if rhythm:
        layers["visualRhythm"] = {**meta, "samples": [
            {"timeMs": row["timeMs"], "rhythms": row["rhythms"]} for row in rows
        ]}
    return layers


def excluded_pixels(image, boxes):
    """Exclude observed faces plus a margin from the camera fit."""
    if not boxes:
        return None
    import numpy as np

    height, width = image.shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    for x, y, w, h in boxes:
        left, right = max(0, int((x - .25 * w) * width)), min(width, int((x + 1.25 * w) * width + 1))
        top, bottom = max(0, int((y - .25 * h) * height)), min(height, int((y + 1.25 * h) * height + 1))
        if right > left and bottom > top:
            mask[top:bottom, left:right] = 255
    return mask


def source_interface_steps(blocks, decoded_shape, source_size):
    """Restore source-pixel spacing after the bounded frame resize."""
    if not source_size or not all(source_size):
        return blocks
    height, width = decoded_shape[:2]
    scales = {"horizontal": source_size[0] / width, "vertical": source_size[1] / height}
    for block in blocks:
        if observation := block.get("rhythm"):
            observation["stepPx"] = round(observation["stepPx"] * scales[observation["axis"]], 2)
    return blocks


def source_rhythm_steps(rhythms, decoded_shape, source_size):
    """Express the apparent rhythm period in original source pixels after decoding."""
    if not source_size or not all(source_size):
        return
    height, width = decoded_shape[:2]
    for pattern in rhythms:
        angle = radians(pattern["angleDeg"])
        x = cos(angle) * source_size[0] / width
        y = sin(angle) * source_size[1] / height
        pattern["stepPx"] = round(pattern["stepPx"] * hypot(x, y), 2)
        pattern["angleDeg"] = round(degrees(atan2(y, x)), 2)


def run(folder):
    """Read the selected frames in order, holding only the last image for roll estimates."""
    import cv2
    from voice_studio.vision.camera_motion import CameraScratch, estimate_camera_motion
    from voice_studio.vision.frame_contrast import ContrastScratch
    from voice_studio.vision.frame_geometry import analyze_frame_geometry
    from voice_studio.vision.frame_texture import TextureScratch
    from voice_studio.vision.frame_texture_grid import TextureGridScratch
    from voice_studio.vision.perspective_tracking import corroborate_families, corroborate_surfaces
    from voice_studio.vision.road_boundary_tracking import carry_road_boundary
    from voice_studio.vision.screen_geometry import interface_blocks

    cv2.setNumThreads(2)
    request = json.loads((folder / "geometry.json").read_text(encoding="utf-8"))
    previous = None
    rows = []
    extension = "png" if request.get("lossless") else "jpg"
    mode = request.get("perspective", perspective_mode())
    texture_grid = request.get("textureGrid", True)
    source_size = request.get("sourceSize")
    texture_scratch = TextureScratch()
    texture_grid_scratch = TextureGridScratch()
    contrast_scratch = ContrastScratch()
    camera_scratch = CameraScratch()
    for index, sample in enumerate(request["samples"]):
        image = cv2.imread(str(folder / f"{index:04d}.{extension}"))
        if image is None:
            previous = None
            continue
        stamp = sample["timeMs"]
        pixel_scale = (1., 1.)
        if source_size and all(source_size):
            height, width = image.shape[:2]
            pixel_scale = (source_size[0] / width, source_size[1] / height)
        facts = analyze_frame_geometry(image, geometry=request["geometry"], rhythm=request["rhythm"], perspective=mode,
                                       texture_scratch=texture_scratch, contrast_scratch=contrast_scratch,
                                       texture_grid=texture_grid, texture_grid_scratch=texture_grid_scratch,
                                       decoded_pixel_scale=pixel_scale)
        source_rhythm_steps(facts["rhythms"], image.shape, source_size)
        row = {"timeMs": stamp, **facts}
        if request["geometry"]:
            blocks = interface_blocks(image, frame_rhythms=facts.get("rhythms"))
            row["interfaceBlocks"] = source_interface_steps(blocks, image.shape, source_size)
            mask = excluded_pixels(image, sample.get("faces"))
            if (previous is not None and sample.get("previousMs") == previous[0]
                    and previous[1].shape == image.shape):
                before, prior_image, prior_facts, prior_mask = previous
                motion = estimate_camera_motion(prior_image, image, previous_geometry=prior_facts,
                                                current_geometry=facts, previous_mask=prior_mask, current_mask=mask,
                                                scratch=camera_scratch)
                row["cameraMotion"] = {"startMs": before, "endMs": stamp, **motion}
                if mode == "tracked":
                    corroborate_families(prior_facts, facts, motion, image.shape, before)
                    corroborate_surfaces(prior_image, image, prior_facts, facts, prior_mask, mask, before)
                    carry_road_boundary(prior_facts, facts, motion, before, image.shape[1] / image.shape[0])
            previous = (stamp, image, facts, mask)
        rows.append(row)
    return rows


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), ensure_ascii=False, allow_nan=False))
