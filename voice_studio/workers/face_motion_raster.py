"""Encode cropped binary masks in the display-oriented source pixel grid."""

from base64 import b64encode

import cv2
import numpy as np

from voice_studio.vision.face_motion_features import mask_parts


def rasterize(mask, width, height, before=None):
    """Subtract openings before computing any inter-frame pixel change."""
    def pixels(ring):
        """Clamp vertices on the right/bottom frame edge to the last pixel."""
        return np.clip(np.rint(np.asarray(ring) * [width, height]), 0, [width-1, height-1]).astype(np.int32)

    rings = [pixels(mask["outer"])]
    if before is not None:
        rings.append(pixels(before["outer"]))
    x, y, w, h = cv2.boundingRect(np.concatenate(rings))

    def fill(shape, outer):
        """Paint within the same bounding rectangle for both native frames."""
        data = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(data, [outer], 255, offset=(-x, -y))
        for hole in shape.get("holes", []):
            cv2.fillPoly(data, [pixels(hole)], 0, offset=(-x, -y))
        return data

    image = fill(mask, rings[0])
    if before is not None:
        image = cv2.bitwise_xor(image, fill(before, rings[1]))
    ok, png = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("Could not encode face mask")
    return {"pixelBox": [x, y, w, h], "pngBase64": b64encode(png).decode("ascii")}


def encode_masks(face, request, previous=None):
    """Keep previous observations intact and never infer movement across missing masks."""
    result = {key: value for key, value in face.items() if key != "masks"}
    features = request.get("features")
    if features is not None and "face" not in features:
        # The tracking box stays in the worker, independent of the published features.
        result.pop("box", None)
    parts = mask_parts(features, request.get("parts"))
    if request["detail"] == "metrics" or not parts:
        return result
    masks = {}
    for key in parts:
        mask = face["masks"].get(key)
        if mask is None:
            continue
        if request["detail"] == "polygons":
            masks[key] = mask
            continue
        before = None
        if request["detail"] == "motion_png":
            if previous is None or key not in previous["masks"]:
                continue
            before = previous["masks"][key]
        masks[key] = rasterize(mask, request["width"], request["height"], before)
    return {**result, "masks": masks}
