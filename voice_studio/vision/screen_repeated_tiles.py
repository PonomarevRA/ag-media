"""Recover short labels and visible marks in rows of repeated UI tiles."""

from dataclasses import dataclass
from pathlib import Path
from shutil import which
from statistics import median

import cv2
import numpy as np

from voice_studio.vision.scene_ocr import ISOLATED_LINE_MODE, TESSDATA, pixel_view, recognize


MAX_TILES = 16
MAX_CONTOURS = 160


@dataclass(frozen=True, slots=True)
class Tile:
    """Visible filled contour, measured in the geometry raster."""

    box: tuple[int, int, int, int]
    fill: float


def filled_tiles(gray):
    """Measure compact bright regions before testing whether they form a row."""
    height, width = gray.shape
    bright = cv2.inRange(gray, 170, 255)
    contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    tiles = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if not (16 <= w <= 220 and 18 <= h <= 180 and .38 <= w / h <= 4):
            continue
        if x < 2 or y < 2 or x + w > width - 2 or y + h > height - 2:
            continue
        fill = cv2.contourArea(contour) / (w * h)
        if fill >= .48:
            tiles.append(Tile((x, y, w, h), fill))
    return sorted(tiles, key=lambda tile: (-tile.fill, tile.box))[:MAX_CONTOURS]


def aligned_rows(tiles):
    """Require a recurring pitch and at least two well-observed tile outlines."""
    proposals = []
    ordered = sorted(tiles, key=lambda tile: tile.box[0])
    for anchor in ordered:
        x, y, width, height = anchor.box
        if anchor.fill < .78:
            continue
        aligned = [
            tile for tile in ordered if tile.box[0] >= x
            and abs(tile.box[1] - y) <= max(2, .09 * height)
            and abs(tile.box[3] - height) <= max(2, .13 * height)
            and .52 * width <= tile.box[2] <= 1.18 * width
        ]
        for index, second in enumerate(aligned[1:], 1):
            pitch = second.box[0] - x
            if pitch < .90 * width:
                continue
            if pitch > 1.50 * width:
                break
            run = [anchor, second]
            tolerance = max(2, .12 * pitch)
            for tile in aligned[index + 1:]:
                error = tile.box[0] - run[-1].box[0] - pitch
                if error > tolerance:
                    break
                if abs(error) <= tolerance:
                    run.append(tile)
            solid = [tile.box[2] for tile in run if tile.fill >= .78 and tile.box[2] >= .84 * width]
            if len(run) >= 3 and len(solid) >= 2:
                proposals.append((run, round(median(solid))))
    consumed = set()
    for run, width in sorted(proposals, key=lambda item: (-len(item[0]), item[0][0].box)):
        if any(tile in consumed for tile in run):
            continue
        consumed.update(run)
        yield run, width


def source_box(box, dimensions, bounds):
    """Project a geometry or native crop box into normalized source coordinates."""
    x, y, w, h = box
    width, height = dimensions
    left, top, span, extent = bounds
    return [round(value, 6) for value in (left + x / width * span, top + y / height * extent,
                                         w / width * span, h / height * extent)]


def top_marks(pixels, partial):
    """Find isolated ink bands with a bright surround in the upper tile interior."""
    height, width = pixels.shape[:2]
    margin = max(2, round(min(height, width) * .04))
    right = round(width * .70) if partial else width - margin
    patch = pixels[margin:round(height * .61), margin:right]
    if min(patch.shape[:2]) < 8:
        return []
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    ink = cv2.inRange(gray, 0, 149)
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink)
    components = []
    for x, y, w, h, count in stats[1:].tolist():
        if (w >= 2 and h >= 5 and count >= 9 and h <= .55 * height and w <= .83 * width
                and x > 0 and y > 0 and x + w < gray.shape[1] and y + h < gray.shape[0]):
            components.append((x, y, w, h))
    bands = []
    for x, y, w, h in sorted(components, key=lambda box: (box[1], box[0])):
        if bands and min(y + h, bands[-1][3]) - max(y, bands[-1][1]) >= .44 * min(h, bands[-1][3] - bands[-1][1]):
            left, top, end, bottom = bands[-1]
            bands[-1] = min(left, x), min(top, y), max(end, x + w), max(bottom, y + h)
        else:
            bands.append((x, y, x + w, y + h))
    marks = []
    for x, y, right, bottom in bands[:3]:
        mask = ink[y:bottom, x:right]
        marks.append(((x + margin, y + margin, right - x, bottom - y), mask))
    return marks


def same_shape(mask, previous):
    """Compare binary marks after the same size normalization."""
    overlap = cv2.countNonZero(cv2.bitwise_and(mask, previous))
    union = cv2.countNonZero(cv2.bitwise_or(mask, previous))
    return union > 0 and overlap / union >= .89


def detail_tiles(pixels, bounds):
    """Return bounded tile geometry plus crops of isolated labels for OCR."""
    height, width = pixels.shape[:2]
    scale = min(1, 1440 / max(width, height))
    geometry_pixels = pixels
    if scale < 1:
        geometry_pixels = cv2.resize(pixels, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(geometry_pixels, cv2.COLOR_BGR2GRAY)
    geometry = gray.shape[1], gray.shape[0]
    entries = []
    for row_number, (run, tile_width) in enumerate(aligned_rows(filled_tiles(gray)), 1):
        if len(entries) + len(run) > MAX_TILES:
            continue
        templates = []
        row_entries = []
        for column, tile in enumerate(run, 1):
            box = source_box(tile.box, geometry, (0, 0, 1, 1))
            crop, actual = pixel_view(pixels, box)
            partial = tile.fill < .75 or tile.box[2] < .84 * tile_width
            detail = {"role": "repeated_tile", "basis": "repeated-filled-contour",
                      "box": source_box(tile.box, geometry, bounds),
                      "row": row_number, "column": column, "partialOutline": partial, "marks": []}
            label_mask = None
            for index, (rect, mask) in enumerate(top_marks(crop, partial)):
                mark_box = source_box(rect, (crop.shape[1], crop.shape[0]), actual)
                mark = {"box": source_box(mark_box, (1, 1), bounds)}
                if index == 0:
                    label_mask = mask
                else:
                    signature = cv2.resize(mask, (24, 24), interpolation=cv2.INTER_NEAREST)
                    mark["shapeSignature"] = np.packbits(signature != 0).tobytes().hex()
                    group = next((n for n, prior in enumerate(templates, 1) if same_shape(signature, prior)), None)
                    if group is None:
                        templates.append(signature)
                        group = len(templates)
                    mark["shapeGroup"] = group
                detail["marks"].append(mark)
            row_entries.append((detail, label_mask))
        if sum(mask is not None for _, mask in row_entries) >= 2:
            entries.extend(row_entries)
    return entries


def read_tile_labels(entries, folder, *, retry_short=False):
    """Read one magnified line per tile and keep the OCR result on that tile only."""
    jobs, duplicate_reads, seen = [], {}, {}
    for index, (_, mask) in enumerate(entries):
        if mask is None:
            continue
        height, width = mask.shape
        scale = min(5, 96 / height, 240 / width)
        crop = cv2.resize(cv2.bitwise_not(mask), None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        # Give a single narrow glyph enough whitespace for line segmentation.
        crop = cv2.copyMakeBorder(crop, 28, 28, 45, 45, cv2.BORDER_CONSTANT, value=255)
        signature = (crop.shape, crop.tobytes()) if retry_short else None
        if signature in seen:
            duplicate_reads[index] = seen[signature]
            continue
        path = Path(folder) / f"tile-label-{index}.png"
        if cv2.imwrite(str(path), crop):
            jobs.append((index, path, (0, 0, 1, 1), crop.shape[1], crop.shape[0]))
            if signature is not None:
                seen[signature] = index
    tess_ready = jobs and which("tesseract") and all(
        (TESSDATA / f"{name}.traineddata").is_file() for name in ("rus", "eng"))
    readings, statuses = recognize(jobs, line_limit=1, keep_numbers=True, page_mode=ISOLATED_LINE_MODE,
                                    compile_vision=False, backend="tesseract" if tess_ready else None)
    retry = [job for job in jobs if not readings.get(job[0])][:24] if retry_short and tess_ready else []
    if retry:
        extra, states = recognize(retry, line_limit=1, keep_numbers=True, page_mode=8,
                                  compile_vision=False, backend="tesseract", tess_language="eng", tess_min_score=60)
        for index, lines in extra.items():
            if lines and lines[0]["text"].isascii() and lines[0]["text"].isdecimal():
                readings[index] = lines
        statuses.update({f"short-retry-{key}": value for key, value in states.items()})
    for index, prior in duplicate_reads.items():
        if prior in readings:
            readings[index] = readings[prior]
    for index, lines in readings.items():
        if lines and len(label := lines[0]["text"]) <= 12:
            entry = entries[index][0]
            entry["text"] = label
            entry["marks"][0]["text"] = label
    return {f"tiles-{key}": value for key, value in statuses.items()}, len(jobs) + len(retry)


def read_repeated_tiles(image, scope, folder):
    """Find repeated compact UI tiles in a screenshot and read their visible labels."""
    pixels, bounds = pixel_view(image, scope)
    entries = detail_tiles(pixels, bounds)
    statuses, jobs = read_tile_labels(entries, folder)
    return [entry for entry, _ in entries], statuses, jobs
