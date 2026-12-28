"""Compute only pixel-dependent UI proposals while face windows are pending."""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

from voice_studio.core.analysis_cancel import check_cancelled
from voice_studio.inference_pilot import event

# Keep an incomplete prefix useful even under contention with speech and masks.
WORK_SECONDS = 9
MAX_ROWS = 1024


def prepare_ui(samples, sampling):
    """Use the private JPEG folder and isolated vision runtime. Cancellation propagates."""
    from voice_studio.vision.video_revolver import VISION, run_worker
    from voice_studio.vision.scene.worker_scope import graphic_preparation_parallel

    if not samples or not graphic_preparation_parallel():
        return None
    check_cancelled()
    started = monotonic()
    # The plan can change after masks arrive. Never publish shot or anchor decisions.
    flags = [int(bool(row.get("ocr"))) + 2 * int(not row.get("changeOnly"))
             for row in samples.plan[:MAX_ROWS]]
    try:
        data = run_worker("voice_studio.vision.scene.early_ui", [samples.folder, json.dumps(flags)],
                          [VISION], timeout=WORK_SECONDS + 4)
    except (BrokenPipeError, ConnectionResetError):
        raise
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        event("scene_early_ui_skip", reason=type(error).__name__)
        return None
    check_cancelled()
    event("scene_early_ui", sampling=sampling, frames=len(data["frames"]),
          elapsed_ms=round((monotonic() - started) * 1000))
    return data


def pixel_key(image):
    """Bind measurements to the actual BGR bytes and shape, independent of filenames."""
    return f"{image.shape}:{image.dtype}:{sha256(image).hexdigest()}"


def lookup(data, image):
    """Match one versioned pixel record or leave the regular computation enabled."""
    if not isinstance(data, dict) or os.getenv("AG_DAG_UI") != "1" or not image.flags.c_contiguous:
        return None
    import cv2
    frames = data.get("frames")
    if data.get("revision") != f"ui1/{cv2.__version__}" or not isinstance(frames, dict):
        return None
    row = frames.get(pixel_key(image))
    return row if isinstance(row, dict) else None


def measure(folder, flags):
    """Read one JPEG at a time, keeping only tile counts and raw contour proposals."""
    import cv2
    from voice_studio.vision.scene_prefetch import MAX_PIXELS, graphic_tile_count
    from voice_studio.vision.ui_static_regions import outline_candidates

    deadline = monotonic() + WORK_SECONDS
    finished = folder / ".ui-complete"
    from voice_studio.vision.scene.frame_pages import open_pages
    pages = open_pages(folder)
    frames = {}
    for index, flag in enumerate(flags[:MAX_ROWS]):
        if monotonic() >= deadline or finished.exists():
            break
        if not flag:
            continue
        path = folder / f"{index:04}.jpg"
        image = pages.decode(path, cv2) if pages else cv2.imread(str(path))
        if image is None or image.shape[0] * image.shape[1] > MAX_PIXELS:
            continue
        row = frames.setdefault(pixel_key(image), {})
        try:
            if flag & 2 and "outlines" not in row:
                row["outlines"] = outline_candidates(image)
            if flag & 1 and "tiles" not in row:
                row["tiles"] = graphic_tile_count(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        except cv2.error:
            continue
    return {"revision": f"ui1/{cv2.__version__}", "frames": frames}


if __name__ == "__main__":
    import cv2
    cv2.setNumThreads(0)
    print(json.dumps(measure(Path(sys.argv[1]), json.loads(sys.argv[2]))))
