"""Find candidate interface blocks inside visually separated screen recordings."""

import cv2

from voice_studio.vision.scene_ocr import pixel_view
from voice_studio.vision.scene_objects import containing_fraction, iou
from voice_studio.vision.screen_analysis import side_panel
from voice_studio.vision.screen_geometry_rhythm import panel_rhythm_evidence
from voice_studio.vision.screen_layout import _geometry, _project_box
from voice_studio.vision.screen_ui import shape_candidates

MAX_BLOCKS = 16


def interface_blocks(image, *, frame_rhythms=None):
    """Return normalized outlines and separately recorded repeat evidence in a split-screen panel."""
    panel = side_panel(image)
    if panel is None:
        return []
    crop, source = pixel_view(image, panel["box"])
    height, width = crop.shape[:2]
    if min(width, height) < 96:
        return []
    # Work in a bounded raster, retaining normalized geometry for the original frame.
    ratio = min(1, 720 / max(width, height))
    if ratio < 1:
        crop = cv2.resize(crop, (round(width * ratio), round(height * ratio)), interpolation=cv2.INTER_AREA)
    height, width = crop.shape[:2]
    fields, icons = shape_candidates(crop)
    geometry = _geometry(crop, (0, 0, 1, 1))
    if geometry is None:
        return []
    edges, _, outlines, filled = geometry
    options = [{"kind": "field-shape", "box": _project_box(box, source, width, height), "basis": "wide-neutral-control"}
               for box in fields]
    contour_evidence = [box for box in outlines if box[2] >= 1.25 * box[3]]
    contour_count = len(fields) + len(contour_evidence)
    measured_cells, wide_blocks = panel_rhythm_evidence(crop, source, icons, frame_rhythms, contour_count=contour_count)
    wide_blocks = [box for box in wide_blocks if all(iou(box, other) < .65 for other in contour_evidence)]
    if contour_count + len(wide_blocks) < 2 and len(measured_cells) < 3:
        return []
    unit = {"horizontal": source[2] * image.shape[1] / width,
            "vertical": source[3] * image.shape[0] / height}
    grid_locations = []
    for box, (basis, axis, step, support) in sorted(measured_cells.items(), key=lambda item: (item[0][1], item[0][0])):
        location = _project_box(box, source, width, height)
        grid_locations.append(location)
        options.append({"kind": "grid-cell", "box": location, "basis": basis,
                        "rhythm": {"axis": axis, "stepPx": round(step * unit[axis], 2), "support": support}})
    for index, box in enumerate(outlines):
        if box[2] < box[3] * 1.25:
            continue
        kind = "filled-control" if index < filled else "outlined-block"
        location = _project_box(box, source, edges.shape[1], edges.shape[0])
        if all(containing_fraction(cell, location) < .86 for cell in grid_locations):
            options.append({"kind": kind, "box": location, "basis": "visible-contour"})
    options.extend({"kind": "outlined-block", "box": _project_box(box, source, width, height),
                    "basis": "locally-closed-visible-region"} for box in wide_blocks)
    blocks = []
    for option in options:
        if all(iou(option["box"], existing["box"]) < .65 for existing in blocks):
            blocks.append(option)
        if len(blocks) >= MAX_BLOCKS - 1:
            break
    if len(blocks) < 2:
        return []
    return [{"kind": "screen", "box": list(source), "basis": "vertical-seam-and-interface-shapes"}, *blocks]
