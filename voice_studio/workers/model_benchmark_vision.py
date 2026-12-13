"""Use the optional vision runtime to measure a single provider on one common image."""

import json
from pathlib import Path
import sys


def read_image(path, capability):
    """Run one provider. Return text, observed COCO labels or normalized near-depth error."""
    import cv2

    image = cv2.imread(str(path))
    if image is None:
        raise ValueError("Unreadable image")
    if capability == "vision.depth":
        from voice_studio.vision.depth_anything import DepthEstimator
        import numpy as np

        reference = cv2.imread(sys.argv[3], cv2.IMREAD_GRAYSCALE)
        if reference is None or reference.shape != image.shape[:2]:
            raise ValueError("Provide a reference map matching the input dimensions")
        prediction = DepthEstimator().estimate(image)
        return float(np.mean(np.abs(prediction - reference.astype(np.float32) / 255)))
    if capability == "vision.objects":
        from voice_studio.vision.image_objects import detect_image_objects
        result = detect_image_objects(image, "fast")
        if result["objectStatus"] != "ok":
            raise ValueError("Object model unavailable")
        return [item["label"] for item in result["objects"]]

    from voice_studio.vision.scene_ocr import FULL, recognize
    height, width = image.shape[:2]
    readings, statuses = recognize([(0, path, FULL, width, height)], keep_numbers=True)
    if statuses and "ok" not in statuses.values():
        raise ValueError("OCR unavailable or incomplete")
    lines = sorted(readings.get(0, []), key=lambda row: (row["box"][1], row["box"][0]))
    return " ".join(row["text"] for row in lines)


if __name__ == "__main__":
    print(json.dumps(read_image(Path(sys.argv[1]), sys.argv[2])))
