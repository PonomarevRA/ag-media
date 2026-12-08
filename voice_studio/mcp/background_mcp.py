"""Expose shot-local background preparation and refinement evidence to agents."""

import json
from math import isfinite
from pathlib import Path
import re
import subprocess
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, StrictInt

from voice_paths import publish_directory, temporary_directory
from voice_studio.core.mcp_lanes import AsyncWorkLane
from voice_studio.graph.media_graph_frame import image_dimensions
from voice_studio.graph.media_graph_model import box_coordinates
from voice_studio.graph.media_graph_store import checked_source, identify
from voice_studio.mcp.screen_mcp import screenshot_bytes
from voice_studio.vision.video_revolver import VISION, run_worker


class FrameMask(BaseModel):
    """Describe foreground at one requested source millisecond."""

    at_ms: StrictInt
    boxes: list[tuple[float, float, float, float]] | None = None
    mask_png: str | None = None
    clear: bool = False


class EnvironmentDonor(BaseModel):
    """Connect one static surface in a donor frame with the corresponding target region."""

    surface_id: str
    label: str
    frame: FrameMask
    source_polygon: list[tuple[float, float]]
    target_polygon: list[tuple[float, float]]


def stage_environment(environment, folder, reference):
    """Validate finite surface observations and stage any associated foreground masks."""
    specs = []
    for index, item in enumerate(environment, 13):
        if (not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", item.surface_id)
                or not item.label.strip() or len(item.label) > 80):
            raise ValueError("Нужны стабильный ID поверхности и подпись до 80 символов.")
        if not 0 <= item.frame.at_ms <= 7_200_000 or item.frame.at_ms == reference:
            raise ValueError("Поверхность должна наблюдаться в другом кадре исходника.")
        for polygon in (item.source_polygon, item.target_polygon):
            if not 3 <= len(polygon) <= 24 or not all(isfinite(value) and 0 <= value <= 1
                                                     for point in polygon for value in point):
                raise ValueError("Укажи многоугольник из 3–24 точек в нормализованных координатах.")
        specs.append({"surface_id": item.surface_id, "label": item.label,
                      "source_polygon": item.source_polygon, "target_polygon": item.target_polygon,
                      "frame": stage_mask(item.frame, folder, index)})
    return specs


def stage_mask(frame, folder, index):
    """Copy an explicit full-frame PNG or validate normalized tracked geometry."""
    if sum((bool(frame.boxes), bool(frame.mask_png), frame.clear)) != 1:
        raise ValueError("Для кадра укажи один источник маски: boxes, mask_png или clear.")
    result = {"at_ms": frame.at_ms}
    if frame.boxes:
        if len(frame.boxes) > 32 or not all(box_coordinates(box) and min(box[2:]) > 0 for box in frame.boxes):
            raise ValueError("Нужно до 32 нормализованных рамок [x, y, width, height].")
        result["boxes"] = frame.boxes
    if frame.mask_png:
        source = Path(frame.mask_png).expanduser()
        if not source.is_absolute():
            raise ValueError("Укажи абсолютный путь к PNG маски.")
        data = screenshot_bytes(source)
        width, height = image_dimensions(data)
        if not (0 < width * height <= 8_500_000):
            raise ValueError("Маска должна содержать до 8,5 млн пикселей.")
        staged = folder / f"mask-{index}.png"
        staged.write_bytes(data)
        result["mask"] = str(staged)
    return result


def prepare_background(output, file_path, start_ms, end_ms, reference, donors, mode, margin_px, expected_sha256,
                       environment=(), *, depth_assist=True):
    """Stage and publish a complete background bundle with pinned source identity."""
    frames = [reference, *donors]
    times = {frame.at_ms for frame in frames}
    if not 0 <= start_ms < end_ms <= 7_200_000 or end_ms - start_ms > 30_000:
        raise ValueError("Укажи границы одного плана длительностью до 30 секунд.")
    if not 0 <= len(donors) <= 12 or len(times) != len(frames) or not all(start_ms <= t < end_ms for t in times):
        raise ValueError("Нужны уникальные таймкоды внутри плана и до 12 соседних кадров.")
    if reference.clear or not 0 <= margin_px <= 24 or mode not in ("temporal", "texture"):
        raise ValueError("Задай маску основного кадра, режим temporal/texture и отступ 0–24 пикселя.")
    if len(environment) > 4:
        raise ValueError("Можно передать до четырёх наблюдений поверхностей окружения.")
    source = identify(file_path)
    if expected_sha256 is not None and expected_sha256 != source["sha256"]:
        raise ValueError("Маски относятся к другому исходнику.")
    with temporary_directory(prefix="shot-background-") as scratch:
        folder = Path(scratch)
        staging = folder / "result"
        staging.mkdir(mode=0o700)
        specs = [stage_mask(frame, folder, index) for index, frame in enumerate(frames)]
        options = {"frames": specs, "endMs": end_ms, "width": 1280, "marginPx": margin_px, "mode": mode,
                   "environment": stage_environment(environment, folder, reference.at_ms),
                   "depthAssist": depth_assist}
        try:
            result = run_worker("voice_studio.vision.background_scene",
                                [source["path"], folder, staging, json.dumps(options)], [VISION], timeout=90)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            raise ValueError("Не удалось подготовить фон плана. Проверь исходник и модуль компьютерного зрения.") from error
        if "error" in result:
            raise ValueError(result["error"])
        checked_source(source)
        result.update({"schemaVersion": "ag-media/background/1", "sourceSha256": source["sha256"],
                       "shotStartMs": start_ms, "shotEndMs": end_ms, "mode": mode, "maskMarginPx": margin_px,
                       "mapLegend": {"removalMask": "255 = removed region",
                                     "refinementMask": "255 = spatial fill or strong donor seam",
                                     "visibleDonorCount": "pixel value = eligible frame count",
                                     **({"relativeDepth": "16-bit relative proximity of the original frame, brighter is nearer"}
                                        if "relativeDepth" in result["artifacts"] else {}),
                                     "donorIndex": "0 = not transferred, 1–12 = donors[].index, "
                                                   "13–16 = environmentProfile.surfaces[].donorIndex"}})
        manifest = staging / "manifest.json"
        manifest.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        output.mkdir(parents=True, exist_ok=True)
        bundle = output / f"shot-background-{uuid4().hex}"
        publish_directory(staging, bundle)
    return {**result, "manifestPath": str(bundle / "manifest.json"),
            "artifacts": {key: str(bundle / name) for key, name in result["artifacts"].items()}}


def register_background(mcp, output):
    """Register background rendering in its own bounded worker lane."""
    lane = AsyncWorkLane("shot-background", capacity=2)

    @mcp.tool()
    async def video_background_prepare(file_path: str, start_ms: StrictInt, end_ms: StrictInt,
                                       reference: FrameMask, donors: list[FrameMask],
                                       mode: Literal["temporal", "texture"] = "texture",
                                       margin_px: StrictInt = 6, expected_sha256: str | None = None,
                                       environment: list[EnvironmentDonor] | None = None,
                                       depth_assist: bool = True) -> dict:
        """Prepare one background from a local shot and optional nearby donor frames.
        The shot is a half-open source-clock interval. Each frame uses one foreground
        input: normalized boxes, a full-frame PNG with white foreground, or clear=true
        for an inspected donor. Pass source SHA-256 when reusing analysis. The result
        includes original frame, plate, edit mask, refinement mask, donor maps and
        native PTS in the manifest. Send the plate, original and refinement mask to
        an inpainting model for optional local refinement. Temporal mode uses a
        smooth fallback; texture mode reuses visible texture in the remaining gaps.
        When installed, relative depth guides texture selection and is exported as
        a 16-bit PNG of the original frame. Set depth_assist=false for comparison.
        To reuse a road, wall or other static surface across cuts, pass up to four
        environment observations with a stable surface_id and matching normalized
        polygons in the source and target. Only geometry verified on visible anchors
        may transfer. The manifest records every attempted match and its evidence.
        """
        return await lane.run(prepare_background, output, file_path, start_ms, end_ms,
                              reference, donors, mode, margin_px, expected_sha256, environment or (),
                              depth_assist=depth_assist)

    return lane
