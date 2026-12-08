"""Decode masked source frames and export one background plate and evidence maps."""

import json
from pathlib import Path
import sys

import cv2
import numpy as np

from voice_studio.graph.media_graph_frame import pixel_box
from voice_studio.graph.media_graph_interval_frames import assign_frames, selected_frames
from voice_studio.vision.background_repair import repair_background
from voice_studio.vision.background_surfaces import surface_mask
from voice_studio.vision.depth_anything import DepthPass


def read_mask(spec, width, height):
    """Convert a full-frame mask or normalized exclusion boxes to processing pixels."""
    if spec.get("mask"):
        image = cv2.imread(spec["mask"], cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError("Не удалось прочитать PNG маски.")
        if abs(image.shape[1] * height - image.shape[0] * width) > max(width, height):
            raise ValueError("Пропорции маски должны совпадать с кадром.")
        return cv2.resize(image, (width, height), interpolation=cv2.INTER_NEAREST) > 0
    result = np.zeros((height, width), bool)
    for box in spec.get("boxes") or ():
        bounds = pixel_box(box, width, height)
        if bounds is None:
            raise ValueError("Рамка маски слишком мала при текущем разрешении.")
        x, y, w, h = bounds
        result[y:y+h, x:x+w] = True
    return result


def decode_inputs(source, folder, specs, end_ms, width):
    """Pair explicit masks with decoded source PTS, rejecting duplicate donor frames."""
    requests = [{"requestedMs": spec["at_ms"]} for spec in specs]
    decoded = selected_frames(source, folder, requests, end_ms, width)
    frames, timestamps, seen = [], [], set()
    for spec, (clock, path) in zip(specs, assign_frames(requests, decoded, end_ms), strict=True):
        if path is None or clock["deltaMs"] > 250:
            raise ValueError("Указанный таймкод не соответствует кадру внутри выбранного плана.")
        pts = (clock["sourcePts"], clock["sourceTimeBase"])
        if pts in seen:
            raise ValueError("Два таймкода относятся к одному исходному кадру.")
        seen.add(pts)
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError("Не удалось прочитать исходный кадр.")
        h, w = image.shape[:2]
        frames.append((image, read_mask(spec, w, h)))
        timestamps.append(clock)
    return frames, timestamps


def write_maps(folder, reference, result, hole, refine, seen, donor_index):
    """Write shared-coordinate PNGs, including raw integer evidence maps."""
    artifacts = {
        "sourceFrame": ("source.png", reference),
        "cleanPlate": ("background.png", result),
        "removalMask": ("removal-mask.png", hole.astype(np.uint8) * 255),
        "refinementMask": ("refinement-mask.png", refine.astype(np.uint8) * 255),
        "visibleDonorCount": ("donor-count.png", seen),
        "donorIndex": ("donor-index.png", donor_index),
    }
    for filename, image in artifacts.values():
        if not cv2.imwrite(str(folder / filename), image):
            raise OSError(f"Не удалось записать {filename}.")
    return {key: filename for key, (filename, _) in artifacts.items()}


def write_surface_references(folder, surfaces, environment, artifacts):
    """Export bounded reference crops and visible pixels for an agent's second pass."""
    by_index = {item["donorIndex"]: item for item in environment}
    for index, image, excluded, spec, _ in surfaces:
        region = surface_mask(spec["source_polygon"], excluded.shape)
        x, y, w, h = cv2.boundingRect(region.astype(np.uint8))
        if not w or not h:
            continue
        crop = np.s_[y:y+h, x:x+w]
        visible = region & ~excluded
        record = by_index[index]
        record["referenceBox"] = [x, y, w, h]
        record["referenceArtifacts"] = {}
        for role, array in (("image", image[crop]), ("visibilityMask", visible[crop].astype(np.uint8) * 255)):
            key = f"environment{index}-{role}"
            filename = f"{key}.png"
            if not cv2.imwrite(str(folder / filename), array):
                raise OSError(f"Не удалось записать {filename}.")
            artifacts[key] = filename
            record["referenceArtifacts"][role] = key


def prepare_scene(source, scratch, output, options):
    """Build one shot-local plate and report frame times and observed pixel coverage."""
    cv2.setNumThreads(2)
    frames, times = decode_inputs(source, scratch, options["frames"], options["endMs"], options["width"])
    reference, mask = frames[0]
    if any(frame.shape != reference.shape for frame, _ in frames):
        raise ValueError("Кадры имеют разные размеры.")
    donors = [(index, image, matte) for index, (image, matte) in enumerate(frames[1:], 1)]
    surfaces = []
    for index, surface in enumerate(options.get("environment", []), 13):
        decode_folder = scratch / f"surface-{index}"
        decode_folder.mkdir()
        spec = surface["frame"]
        inputs, clocks = decode_inputs(source, decode_folder, [spec], spec["at_ms"] + 251, options["width"])
        image, matte = inputs[0]
        if image.shape != reference.shape:
            raise ValueError("Размер кадра поверхности отличается от основного.")
        surfaces.append((index, image, matte, surface, clocks[0]))
    texture = options["mode"] == "texture"
    depth_pass = DepthPass(enabled=texture and options.get("depthAssist", True))
    depth = depth_pass.estimate(reference)
    result, hole, refine, seen, donor_map, accepted, environment = repair_background(
        reference, mask, donors, options["marginPx"], texture, surfaces, relative_depth=depth)
    artifacts = write_maps(output, reference, result, hole, refine, seen, donor_map)
    if depth is not None:
        name = "relative-depth.png"
        if not cv2.imwrite(str(output / name), np.rint(depth * 65535).astype(np.uint16)):
            raise OSError(f"Не удалось записать {name}.")
        artifacts["relativeDepth"] = name
    write_surface_references(output, surfaces, environment, artifacts)
    x, y, w, h = cv2.boundingRect(refine.astype(np.uint8))
    return {"reference": times[0], "donors": [{**time, "index": i} for i, time in enumerate(times[1:], 1)],
            "acceptedDonors": accepted, "width": reference.shape[1], "height": reference.shape[0],
            "removalPixels": int(hole.sum()), "refinementPixels": int(refine.sum()),
            "observedPercent": round(100 * np.count_nonzero(donor_map) / int(hole.sum()), 2),
            "refinementBox": [x, y, w, h] if w else None, "artifacts": artifacts, "depthAssist": depth_pass.report(),
            "environmentProfile": {"surfaces": environment,
                                   "transferredPixels": sum(item["transferredPixels"] for item in environment)}}


if __name__ == "__main__":
    try:
        result = prepare_scene(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), json.loads(sys.argv[4]))
    except (ValueError, OSError) as error:
        result = {"error": str(error)}
    print(json.dumps(result, ensure_ascii=False))
