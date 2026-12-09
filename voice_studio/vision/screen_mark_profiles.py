"""Aggregate visible label and symbol co-occurrences from analyzed screenshots."""

from collections import Counter
import re
from unicodedata import normalize


SIGNATURE = re.compile(r"[a-f0-9]{144}")
MAX_EXAMPLES = 4


def _placement(label, icon, container):
    """Describe the dominant center offset in element-relative units."""
    dx = (icon[0] + icon[2] / 2 - label[0] - label[2] / 2) / container[2]
    dy = (icon[1] + icon[3] / 2 - label[1] - label[3] / 2) / container[3]
    if abs(dx) > abs(dy):
        direction = "right" if dx > 0 else "left"
    else:
        direction = "below" if dy > 0 else "above"
    return direction, [round(dx, 3), round(dy, 3)]


def _group_for(signature, groups):
    """Find a shape by foreground IoU against the first observed exemplar."""
    bitmap = int(signature, 16)
    best, similarity = None, .89
    for group in groups:
        prior = group["bitmap"]
        union = (bitmap | prior).bit_count()
        if union and (score := (bitmap & prior).bit_count() / union) >= similarity:
            best, similarity = group, score
    if best is not None:
        return best
    group = {"shapeId": len(groups) + 1, "signature": signature, "bitmap": bitmap, "links": {}}
    groups.append(group)
    return group


def _observations(report):
    """Yield a local OCR anchor and its neighboring symbols within the same tile."""
    for element in (report.get("interface") or {}).get("elements", ()):
        if element.get("role") != "repeated_tile" or not (marks := element.get("marks")):
            continue
        anchor = marks[0]
        text = " ".join(normalize("NFKC", anchor.get("text", "")).split())
        if not text:
            continue
        for mark in marks[1:]:
            signature = mark.get("shapeSignature")
            if isinstance(signature, str) and SIGNATURE.fullmatch(signature):
                yield text, element, anchor["box"], mark["box"], signature


def build_mark_profiles(reports):
    """Return shape and label indexes with support from distinct image hashes.

    Reports come from the local screenshot worker. Reusing one image never
    increases support. Separate shapes may have the same label.
    """
    seen_images = set()
    groups = []
    for report in reports:
        source = report.get("source") or {}
        digest = source.get("sha256")
        if not digest or digest in seen_images:
            continue
        seen_images.add(digest)
        for text, element, text_box, icon_box, signature in _observations(report):
            group = _group_for(signature, groups)
            label_key = text.casefold()
            link = group["links"].setdefault(label_key, {
                "text": text, "images": set(), "occurrences": 0, "placements": Counter(), "examples": []})
            direction, offset = _placement(text_box, icon_box, element["box"])
            if digest not in link["images"] and len(link["examples"]) < MAX_EXAMPLES:
                link["examples"].append({"sourceSha256": digest, "elementId": element.get("elementId"),
                                         "textBox": text_box, "iconBox": icon_box, "offset": offset})
            link["images"].add(digest)
            link["occurrences"] += 1
            link["placements"][direction] += 1
    shapes, by_label = [], {}
    for group in groups:
        shape_id = group["shapeId"]
        labels = []
        for key, link in group["links"].items():
            count = len(link["images"])
            labels.append({"text": link["text"], "observations": link["occurrences"], "imageSupport": count,
                           "status": "repeated" if count >= 2 else "observed",
                           "placements": dict(link["placements"]), "examples": link["examples"]})
            by_label.setdefault(key, []).append(shape_id)
        shapes.append({"shapeId": shape_id, "signature": group["signature"], "labels": labels})
    return {"schemaVersion": "ui-mark-profiles/1", "imageCount": len(seen_images),
            "shapes": shapes, "shapeIdsByLabel": by_label}
