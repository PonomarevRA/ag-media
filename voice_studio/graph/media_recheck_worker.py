"""Run Studio vision engines once per batch in the provisioned vision runtime."""

import json
from pathlib import Path
import subprocess
import sys

from voice_paths import model_path


def display_retry(paths, results):
    """Re-read the title band of a geometrically verified laptop on each view."""
    from voice_studio.vision.screen_perspective_ocr import add_display_readings, display_jobs, measure_display

    displays = []
    for index, result in enumerate(results):
        for item in result.get("objects", []):
            if item["label"] == "laptop":
                frame = measure_display(index, 0, paths[index], item)
                if frame is None:
                    frame = measure_display(index, 0, paths[index], {**item, "box": [0, 0, 1, 1]})
                if frame is not None:
                    displays.append(frame)
                break
    if not displays:
        return "no-verified-display"
    _, jobs = display_jobs(paths[0].parent, displays)
    readings = {index: list(row.get("ocr", [])) for index, row in enumerate(results)}
    count, engines = add_display_readings(jobs, readings, page_mode=7)
    for frame in displays:
        if readings[frame.stamp]:
            results[frame.stamp]["ocr"] = readings[frame.stamp]
    return {"verified": len(displays), "added": count, "engines": engines}


def recognize_crops(paths, mode):
    """Report unmerged observations per crop, leaving missing engines distinct from empty results."""
    import cv2
    from voice_studio.vision.scene_objects import ObjectDetector
    from voice_studio.vision.scene_ocr import FULL, ISOLATED_LINE_MODE, recognize

    cv2.setNumThreads(1)
    results = [{} for path in paths]
    status = {}
    if mode in ("ocr", "both"):
        jobs = []
        for index, path in enumerate(paths):
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError("Invalid crop.")
            height, width = image.shape[:2]
            jobs.append((index, path, FULL, width, height))
        try:
            page_mode = ISOLATED_LINE_MODE if jobs[0][3] > 3 * jobs[0][4] else 11
            readings, engines = recognize(jobs, keep_numbers=True, page_mode=page_mode, line_limit=16)
            status["ocr"] = engines
            for index, result in enumerate(results):
                if index in readings or "ok" in engines.values():
                    result["ocr"] = readings.get(index, [])
        except (ValueError, RuntimeError, OSError, subprocess.SubprocessError, cv2.error):
            status["ocr"] = {"status": "unavailable"}
    if mode in ("objects", "both"):
        status["objects"] = "unavailable"
        try:
            detector = ObjectDetector(model_path("vision", "nanodet.onnx"), reuse_views=True)
            for path, result in zip(paths, results):
                image = cv2.imread(str(path))
                if image is not None:
                    result["objects"] = detector.detect(image, sectors=False)[:20]
            status["objects"] = "ok" if all("objects" in row for row in results) else "partial"
        except (ValueError, RuntimeError, OSError, cv2.error):
            if any("objects" in row for row in results):
                status["objects"] = "partial"
    if mode == "both":
        try:
            status["display"] = display_retry(paths, results)
        except (ValueError, RuntimeError, OSError, cv2.error, subprocess.SubprocessError):
            status["display"] = "unavailable"
    return {"engines": status, "results": results}


if __name__ == "__main__":
    print(json.dumps(recognize_crops([Path(name) for name in sys.argv[2:]], sys.argv[1]), allow_nan=False))
