"""Locate changed pixels in two equally sized oriented screenshots."""

import json
import sys

import cv2
import numpy as np

MAX_COMPARE_SIDE = 1280
PIXEL_DELTA = 24


def compare_pixels(reference_path, candidate_path):
    """Measure aligned colors and return changed boxes in normalized coordinates."""
    reference = cv2.imread(str(reference_path))
    candidate = cv2.imread(str(candidate_path))
    if reference is None or candidate is None:
        raise ValueError("Не удалось декодировать пару изображений.")
    if reference.shape != candidate.shape:
        return {"status": "different-dimensions", "regions": []}
    height, width = reference.shape[:2]
    if max(width, height) > MAX_COMPARE_SIDE:
        scale = MAX_COMPARE_SIDE / max(width, height)
        width, height = max(1, round(width * scale)), max(1, round(height * scale))
        reference = cv2.resize(reference, (width, height), interpolation=cv2.INTER_AREA)
        candidate = cv2.resize(candidate, (width, height), interpolation=cv2.INTER_AREA)
    mask = np.max(cv2.absdiff(reference, candidate), axis=2) > PIXEL_DELTA
    joined = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8))
    count, _, regions, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    minimum_area = max(5, mask.size * .00002)
    significant = (region for region in regions[1:count] if region[cv2.CC_STAT_AREA] >= minimum_area)
    ranked = sorted(significant, key=lambda row: -int(row[cv2.CC_STAT_AREA]))
    boxes = []
    for x, y, w, h, area in ranked[:32]:
        boxes.append({"box": [x / width, y / height, w / width, h / height]})
    return {"status": "ok", "changedFraction": round(float(mask.mean()), 6),
            "comparisonSize": [width, height], "channelThreshold": PIXEL_DELTA, "regions": boxes}


if __name__ == "__main__":
    print(json.dumps(compare_pixels(*sys.argv[1:3]), allow_nan=False))
