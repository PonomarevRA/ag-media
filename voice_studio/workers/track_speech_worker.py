"""Rescore a few recovered head windows using aligned Light-ASD audio and crops."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryFile

import cv2
import numpy as np

from voice_studio.vision.activity.frames import GrayFrames
from voice_studio.vision.track_speech_refinement import MIN_CONTEXT_FRAMES, MIN_EARLY_FRAMES, STEP
from voice_studio.workers.light_asd_worker import audio_visual_scores, build_features, load_model


def confirmed_suffix(scores, early_count):
    """Require a positive run joining the same-track positive context."""
    context = scores[early_count:]
    if len(context) < MIN_CONTEXT_FRAMES or context[0] < 0 or np.mean(context >= 0) < .75:
        return 0
    count = 0
    for score in reversed(scores[:early_count]):
        if score < .25:
            break
        count += 1
    return count if count >= MIN_EARLY_FRAMES else 0


def score_window(folder, row, model):
    """Evaluate only the supplied boxes on the source-aligned 25 fps raster."""
    from scipy.io import wavfile
    import torch

    rate, samples = wavfile.read(folder / row["audio"])
    if rate != 16000 or samples.ndim != 1 or samples.dtype != np.int16:
        return None
    early = (row["joinMs"] - row["startMs"]) // STEP
    if len(samples) < len(row["boxes"]) * 640:
        return None
    capture = cv2.VideoCapture(str(folder / row["video"]))
    try:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if min(width, height) <= 0 or abs(capture.get(cv2.CAP_PROP_FPS) - 25) > .01:
            return None
        with TemporaryFile() as storage:
            frames = GrayFrames(storage, width, height)
            track = []
            for index, (x, y, w, h) in enumerate(row["boxes"]):
                valid, image = capture.read()
                if not valid:
                    return None
                frames.append(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
                track.append((index, (x * width, y * height, w * width, h * height)))
            crops, mfcc = build_features(frames, track, samples)
    finally:
        capture.release()
    if len(crops) < early + MIN_CONTEXT_FRAMES:
        return None
    input_rms = float(np.sqrt(np.mean(np.square(samples[:early * 640], dtype=np.float64))))
    if input_rms < 45:
        return {}
    with torch.inference_mode():
        scores = audio_visual_scores(*model, crops, mfcc)
    if len(scores) != len(crops) or not np.isfinite(scores).all():
        return None
    count = confirmed_suffix(scores, early)
    return {"startMs": row["joinMs"] - count * STEP, "endMs": row["joinMs"],
            "cueStartMs": row["cueStartMs"], "activeFrames": count, "basis": "light-asd-early-recheck"} if count else {}


def run(request):
    """Return one bounded result per completed check with no model features in output."""
    config = json.loads(request.read_bytes())
    model = load_model(Path(config["weights"]))
    completed = []
    for row in config["checks"]:
        try:
            evidence = score_window(request.parent, row, model)
        except (OSError, ValueError, cv2.error):
            continue
        if evidence is not None:
            completed.append({key: row[key] for key in ("track", "faceId", "joinMs")} | {"speech": evidence})
    return {"checks": completed}


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), allow_nan=False))
