"""Measure repeated graphic UI marks and captioned avatars in an original frame."""

from dataclasses import dataclass
import re
from statistics import median

import cv2
import numpy as np

from voice_studio.vision.scene_objects import iou
from voice_studio.vision.screen_repeated_tiles import aligned_rows, detail_tiles, filled_tiles, same_shape, source_box

FRAME = (0, 0, 1, 1)
MAX_TILES = 16
MAX_AVATARS = 8


@dataclass(frozen=True, slots=True)
class Pair:
    """Two verified ink components in the raster of a shared bright outline."""

    glyph: tuple
    icon: tuple


def _boxes(mask, height):
    """Keep compact ink components inside an overlapping tile strip."""
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    result = []
    for x, y, w, h, count in stats[1:].tolist():
        if (2 < x and 2 < y and x + w < mask.shape[1] - 2
                and .035 * height <= w <= .28 * height and .09 * height <= h <= .34 * height
                and count >= max(10, .0018 * height * height)):
            result.append((x, y, w, h))
    return result


def _ink_pairs(components, height):
    """Pair aligned labels above pictograms and join adjacent glyphs such as 10."""
    found = []
    for icon in components:
        x, y, w, h = icon
        if not .11 * height <= h <= .23 * height or w / h < .58:
            continue
        labels = []
        for a, b, p, q in components:
            gap = y - b - q
            if -.045 * height <= gap <= .08 * height and q >= .9 * h:
                if abs(a + p / 2 - x - w / 2) <= max(w * .74, .09 * height):
                    labels.append((a, b, p, q))
        if not labels:
            continue
        left, top = min(item[0] for item in labels), min(item[1] for item in labels)
        right, bottom = max(a + p for a, _, p, _ in labels), max(b + q for _, b, _, q in labels)
        if right - left <= .28 * height:
            found.append(Pair((left, top, right - left, bottom - top), icon))
    return found


def _regular_pairs(pairs, height):
    """Select a repeated horizontal series and exclude unrelated stacked typography."""
    best = []
    for first in pairs:
        run = sorted((item for item in pairs if abs(item.glyph[1] - first.glyph[1]) <= .08 * height),
                     key=lambda item: item.icon[0])
        if len(run) < 3:
            continue
        distances = [second.icon[0] - previous.icon[0] for previous, second in zip(run, run[1:])]
        spacing = median(distances)
        if not .18 * height <= spacing <= .47 * height:
            continue
        if max(abs(distance - spacing) for distance in distances) <= .28 * spacing and len(run) > len(best):
            best = run
    return best


def _overlapping_tiles(gray, start_row, allowed):
    """Look for repeated visible label/icon pairs within a merged filled outline."""
    height, width = gray.shape
    bright = cv2.inRange(gray, 170, 255)
    contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    result = []
    for contour in sorted(contours, key=lambda item: cv2.boundingRect(item)[:2])[:180]:
        x, y, w, h = cv2.boundingRect(contour)
        if not (1.18 <= w / h <= 2.7 and .068 * width <= w <= .25 * width
                and .047 * height <= h <= .18 * height and cv2.contourArea(contour) / (w * h) >= .52):
            continue
        ink = cv2.inRange(gray[y:y+round(h*.71), x:x+w], 0, 150)
        pairs = _regular_pairs(_ink_pairs(_boxes(ink, h), h), h)
        if not pairs or len(result) + len(pairs) > allowed:
            continue
        start_row += 1
        result.extend(_visible_tiles(pairs, ink, (x, y), (width, height), start_row))
    return result


def _visible_tiles(pairs, ink, offset, dimensions, row):
    """Expose only the visible fragment of each occluded tile."""
    px, py = offset
    entries = []
    for column, pair in enumerate(pairs, 1):
        x, y, w, h = pair.glyph
        a, b, p, q = pair.icon
        left, top = min(x, a), min(y, b)
        right, bottom = max(x+w, a+p), max(y+h, b+q)
        box = source_box((px+left, py+top, right-left, bottom-top), dimensions, FRAME)
        glyph = {"box": source_box((px+x, py+y,w,h), dimensions, FRAME)}
        symbol = {"box": source_box((px+a, py+b,p,q), dimensions, FRAME)}
        signature = cv2.resize(ink[b:b+q,a:a+p], (24, 24), interpolation=cv2.INTER_NEAREST)
        symbol["shapeSignature"] = np.packbits(signature != 0).tobytes().hex()
        tile = {"role": "repeated_tile", "basis": "overlapping-filled-tile", "partialOutline": True,
                "box": box, "row": row, "column": column, "marks": [glyph, symbol]}
        entries.append((tile, ink[y:y+h,x:x+w]))
    return entries


def _plausible_captions(lines):
    """Select short visible name-like labels without assuming a domain or identity."""
    return [line for line in lines if 2 <= len(line.get("text", "")) <= 35
            and sum(char.isalpha() for char in line["text"].replace("_", "")) >= 2
            and re.fullmatch(r"[\w. -]+", line["text"]) and "box" in line]


def graphic_candidate(image, lines):
    """Return the best visible tile-row length or a candidate repeated caption layout."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return graphic_layout(graphic_tile_count(gray), lines)


def graphic_tile_count(gray):
    """Compute only the image-dependent term before OCR is available."""
    largest = max(gray.shape)
    if largest > 1080:
        gray = cv2.resize(gray, None, fx=1080/largest, fy=1080/largest, interpolation=cv2.INTER_AREA)
    return max((len(row) for row, _ in aligned_rows(filled_tiles(gray))), default=0)


def graphic_layout(count, lines):
    """Check current OCR captions even when a frame had no filled tiles."""
    captions = _plausible_captions(lines)
    for i, left in enumerate(captions):
        x, y, _, h = left["box"]
        if any(abs(y-b) < .025 and abs(x-a) > .28 and .65*h <= q <= 1.50*h
               for a, b, _, q in (right["box"] for right in captions[i+1:])):
            return max(2, count)
    return count


def _avatar_caption(circle, lines, dimensions):
    """Find a caption just below the visible ring, sharing its horizontal centre."""
    x, y, radius = circle
    width, height = dimensions
    matches = []
    for label in lines:
        a, b, w, h = label["box"]
        displacement = abs((a + w / 2) * width - x)
        baseline = b * height - y
        if displacement <= .42 * radius and .71 * radius <= baseline <= 1.21 * radius:
            if .55 * radius <= w * width <= 2.35 * radius and .13 * radius <= h * height <= .56 * radius:
                matches.append((displacement + abs(baseline - radius), label))
    if not matches:
        return None
    _, best = min(matches, key=lambda item: item[0])
    # The focused crop can miss a leading initial that the full frame retained.
    whole = [label for _, label in matches if best["text"].casefold() in label["text"].casefold()
             and iou(best["box"], label["box"]) >= .5]
    return max(whole, key=lambda label: len(label["text"]), default=best)


def _avatar_circles(gray):
    """Find likely circular image frames and bound a separate below-ring label crop."""
    height, width = gray.shape
    scale = min(1., 540 / max(width, height))
    reduced = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else gray
    shortest = min(reduced.shape)
    circles = cv2.HoughCircles(cv2.GaussianBlur(reduced, (5, 5), 0), cv2.HOUGH_GRADIENT, 1.2,
                              shortest * .09, param1=115, param2=24,
                              minRadius=round(shortest*.035), maxRadius=round(shortest*.075))
    if circles is None:
        return []
    candidates = []
    for circle in circles[0][:22]:
        x, y, radius = (float(value) / scale for value in circle)
        left, right = max(0, x-radius), min(width, x+radius)
        top, bottom = max(0, y-radius), min(height, y+radius)
        box = source_box((left, top, right-left, bottom-top), (width, height), FRAME)
        begin, end = max(0, y+.78*radius), min(height, y+1.36*radius)
        if end <= begin:
            continue
        label_left, label_right = max(0, x-1.25*radius), min(width, x+1.25*radius)
        label_box = source_box((label_left, begin, label_right-label_left, end-begin), (width, height), FRAME)
        candidates.append(((x, y, radius), box, label_box, (width, height)))
        if len(candidates) == 2 * MAX_AVATARS:
            break
    return candidates if len(candidates) >= 2 else []


def _captioned_avatars(candidates, lines):
    """Require two distinct circular icons backed by aligned text measurements."""
    captions = _plausible_captions(lines)
    pairs, occupied = [], []
    for (x, y, radius), box, _, dimensions in candidates:
        caption = _avatar_caption((x, y, radius), captions, dimensions)
        if caption is None or any(iou(caption["box"], prior) > .65 for prior in occupied):
            continue
        occupied.append(caption["box"])
        pairs.append((box, caption))
        if len(pairs) == MAX_AVATARS:
            break
    return pairs if len(pairs) >= 2 else []


def _fallback_label(box, lines):
    """Recover a missing isolated read only if one existing OCR line covers the glyph."""
    x, y, w, h = box
    candidates = []
    for item in lines:
        text = item.get("text", "")
        if not 1 <= len(text) <= 4 or not text.isalnum():
            continue
        a, b, p, q = item["box"]
        width = max(0, min(x+w, a+p) - max(x, a))
        height = max(0, min(y+h, b+q) - max(y, b))
        if width * height >= .60 * w * h and p <= 2 * w and q <= 2 * h:
            candidates.append(text)
    return candidates[0] if candidates and len(set(candidates)) == 1 else None


def _tile_elements(tiles, lines):
    """Flatten the visible marks into independently selectable UI elements."""
    elements, shapes = [], []
    for tile in tiles:
        parent = len(elements)
        elements.append({field: tile[field] for field in ("role", "basis", "box", "row", "column", "partialOutline")})
        for index, mark in enumerate(tile["marks"]):
            role = "tile_label" if index == 0 else "pictogram"
            element = {"role": role, "basis": tile["basis"], "box": mark["box"], "parentElement": parent}
            if index == 0 and (label := mark.get("text") or _fallback_label(mark["box"], lines)):
                element["text"] = label
            if signature := mark.get("shapeSignature"):
                bitmap = np.unpackbits(np.frombuffer(bytes.fromhex(signature), dtype=np.uint8)).reshape(24,24)
                group = next((i for i, sample in enumerate(shapes, 1) if same_shape(bitmap, sample)), None)
                if group is None:
                    shapes.append(bitmap)
                    group = len(shapes)
                element.update(shapeGroup=group, shapeSignature=signature)
            elements.append(element)
    return elements


def measure_graphic_ui(image, lines):
    """Collect original-frame geometry and isolate small OCR crops before batching."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    entries = detail_tiles(image, FRAME)
    row = max((tile["row"] for tile, _ in entries), default=0)
    entries.extend(_overlapping_tiles(gray, row, MAX_TILES-len(entries)))
    return entries, _avatar_circles(gray) if entries or len(_plausible_captions(lines)) >= 2 else []


def graphic_ui_elements(entries, avatar_candidates, lines):
    """Build independently selectable UI components from native observations."""
    elements = _tile_elements([tile for tile, _ in entries], lines)
    for box, caption in _captioned_avatars(avatar_candidates, lines):
        parent = len(elements)
        elements.append({"role": "avatar", "basis": "captioned-circular-image", "box": box})
        elements.append({"role": "avatar_caption", "basis": "captioned-circular-image", "box": caption["box"],
                         "text": caption["text"], "parentElement": parent})
    return elements
