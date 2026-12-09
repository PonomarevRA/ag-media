"""Compare visible details of a character against explicitly marked reference regions."""

from dataclasses import dataclass

import cv2
import numpy as np

from voice_studio.vision.track_clarity_plan import overlap
from voice_studio.vision.track_clarity_worker import inner_patch, pixel_box


GROUPS = {
    "left_eye": "eyes", "right_eye": "eyes", "mouth": "mouth",
    "skin": "surface", "beard": "surface", "hair": "surface",
    "ears": "shape", "outline": "shape", "mark": "mark",
}
CONTOUR_GROUPS = {"eyes", "shape", "mark"}
DETAIL_BONUS = .08
DETAIL_MATCH = .80


@dataclass(slots=True)
class Region:
    """One labeled part in coordinates relative to its reference box."""

    name: str
    relative: tuple
    appearance: tuple


def _measure(image, bounds):
    """Measure median crop color and a coarse edge layout when there is enough detail."""
    patch = inner_patch(image, bounds)
    if patch is None:
        return None
    crop = cv2.resize(patch, (32, 32), interpolation=cv2.INTER_AREA)
    median = np.median(crop.reshape(-1, 3), axis=0).astype(np.uint8)
    _, a, b = cv2.cvtColor(median.reshape(1, 1, 3), cv2.COLOR_BGR2LAB)[0, 0]
    color = "#" + "".join(f"{value:02x}" for value in reversed(median))
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 35, 85)
    layout = None
    if cv2.countNonZero(edges) >= 12:
        layout = cv2.resize(edges, (6, 6), interpolation=cv2.INTER_AREA).astype(np.float32)
        layout /= np.linalg.norm(layout)
    return np.float32([a, b]), color, layout


def describe_regions(image, box, labels):
    """Prepare reusable detail templates and report which labeled regions were measurable."""
    templates, observed = [], {}
    x, y, w, h = box
    for name, region in labels.items():
        u, v, rw, rh = region
        relative = ((u - x) / w, (v - y) / h, rw / w, rh / h)
        appearance = _measure(image, pixel_box(region, image.shape[:2]))
        row = {"box": region}
        if appearance is not None:
            _, color, outline = appearance
            row.update(color=color, contourMeasured=outline is not None)
            if name == "skin" or outline is not None or name in {"beard", "hair"}:
                templates.append(Region(name, relative, appearance))
        else:
            row["status"] = "too-small"
        observed[name] = row
    return templates, observed


def _region_score(reference, measured):
    """Compare chroma separately from contours so lighting and expressions have limited influence."""
    chroma, _, outline = reference.appearance
    new_chroma, _, new_outline = measured
    color = max(0., 1. - float(np.linalg.norm(chroma - new_chroma)) / 38.)
    if reference.name == "skin":
        return color
    if outline is None or new_outline is None:
        return color if reference.name in {"beard", "hair"} else None
    shape = min(1., float(np.vdot(outline, new_outline)))
    color_weight = .5 if reference.name in {"beard", "hair", "mark"} else .20
    return (1 - color_weight) * shape + color_weight * color


def compare_regions(image, box, templates):
    """Reward agreement across independent visible parts after the ordinary identity checks."""
    x, y, w, h = box
    scores, supporting = {}, []
    for region in templates:
        a, b, rw, rh = region.relative
        projected = [x + a * w, y + b * h, rw * w, rh * h]
        measured = _measure(image, pixel_box(projected, image.shape[:2]))
        if measured is None or (score := _region_score(region, measured)) is None:
            continue
        scores[region.name] = round(score, 3)
        if score >= DETAIL_MATCH:
            supporting.append(region)
    # A blink, a mouth shape, a beard, or color alone cannot resolve an identity.
    for i, first in enumerate(supporting):
        left = GROUPS[first.name]
        for second in supporting[i + 1:]:
            right = GROUPS[second.name]
            if (left != right and (left in CONTOUR_GROUPS or right in CONTOUR_GROUPS)
                    and overlap(first.relative, second.relative) < .30):
                return DETAIL_BONUS, {"scores": scores, "supportingRegions": [first.name, second.name]}
    return 0., {"scores": scores, "supportingRegions": []}


def prepare_view_regions(views, labels):
    """Keep details paired with the manually verified frame, including lookalike examples."""
    from voice_studio.vision.object_appearance import crop_palette

    templates, observations = [], []
    for (stamp, image, box), regions in zip(views, labels, strict=True):
        parts, observed = describe_regions(image, box, regions)
        templates.append(parts)
        if observed:
            crop = inner_patch(image, pixel_box(box, image.shape[:2]))
            palette = crop_palette(crop.reshape(-1, 3)) if crop is not None else []
            observations.append({"timeMs": stamp, "box": box, "palette": palette, "regions": observed})
    return templates, observations
