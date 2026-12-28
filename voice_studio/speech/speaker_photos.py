"""Sample visible faces from local video using YuNet in the vision runtime."""

from voice_studio.mod_runtime import model_resource, is_replacement

from base64 import b64encode
import json
import os
import subprocess
import sys
from time import perf_counter

import cv2
import numpy as np


def _read_frame(source, formats, time_ms, native, *, ppm=False):
    """Seek on the source clock and decode one image, preserving the normal JPEG preview."""
    pilot = native and os.getenv("AG_MEDIA_PILOT") == "1"
    encoding = ["-c:v", "ppm" if ppm else "png"] if native else [
        "-vf", "scale=640:640:force_original_aspect_ratio=decrease", "-c:v", "mjpeg"]
    decoding = []
    if pilot and os.getenv("AG_DAG_FRAME_THREADS") == "1":
        # Do not create a machine-wide thread pool to decode a single requested frame.
        decoding = ["-threads:v", "2"]
        encoding.extend(["-threads:v", "1"])
    if pilot and not ppm and os.getenv("AG_DAG_PNG_PIPE") == "1":
        encoding.extend(["-compression_level", "0"])
    started = perf_counter()
    encoded = subprocess.check_output(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-protocol_whitelist", "file,pipe",
         "-format_whitelist", formats, "-ss", f"{time_ms / 1000:.3f}", *decoding, "-i", source,
         "-map", "0:V:0", "-an", "-frames:v", "1",
         *encoding, "-f", "image2pipe", "pipe:1"],
        stderr=subprocess.DEVNULL, timeout=4,
    )
    if ppm:
        frame = _ppm_bgr(encoded)
    else:
        frame = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR) if encoded else None
    if pilot and os.getenv("AG_DAG_PROFILE") == "1":
        from voice_studio.inference_pilot import event
        event("native_frame", elapsed_ms=round((perf_counter() - started) * 1000),
              size=len(encoded), ppm=ppm)
    return frame


def _ppm_bgr(data):
    """Accept only FFmpeg's packed RGB8 output. Preserve every byte after the header."""
    if not data.startswith(b"P6\n"):
        return None
    end = data.find(b"\n255\n", 3, 64)
    if end < 0:
        return None
    width, height = map(int, data[3:end].split())
    offset = end + 5
    if min(width, height) <= 0 or width * height * 3 != len(data) - offset:
        return None
    rgb = np.frombuffer(data, dtype=np.uint8, offset=offset).reshape(height, width, 3)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def frame_at(source, formats, time_ms, *, native=False):
    """Borrow exact native pixels when an ordered source reader owns this scan."""
    if native and os.getenv("AG_DAG_CURSOR") == "1":
        from voice_studio.vision.resident_video import native_view
        view = native_view(source, formats, time_ms)
        if view is not None:
            return view
    if native and os.getenv("AG_MEDIA_PILOT") == "1" and os.getenv("AG_DAG_RGB_PIPE") == "1":
        try:
            frame = _read_frame(source, formats, time_ms, True, ppm=True)
            if frame is not None:
                return frame
        except (ValueError, subprocess.CalledProcessError, cv2.error):
            pass
    return _read_frame(source, formats, time_ms, native)


def thumbnail(frame, box):
    """Encode a small square crop, including a margin around the detected face."""
    x, y, width, height = box[:4]
    radius = max(width, height) * .63
    cx, cy = x + width / 2, y + height / 2
    matrix = np.array([[2 * radius / 128, 0, cx - radius],
                       [0, 2 * radius / 128, cy - radius]], dtype=np.float32)
    crop = cv2.warpAffine(frame, matrix, (128, 128), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
    ok, image = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 78])
    return b64encode(image).decode("ascii") if ok else None


def collect(source, model, formats, phrases):
    """Return visible photo candidates by phrase start; their identities are unknown."""
    cv2.setNumThreads(1)
    model = str(model_resource('vision.faces', 'builtin.yunet', model))
    detector = cv2.FaceDetectorYN.create(model, "", (320, 320), .78, .30, 500)
    from concurrent.futures import ThreadPoolExecutor
    from voice_studio.model_manager import MANAGER

    def decode(phrase):
        """Seek independent phrase frames, retaining exact midpoint and codec settings."""
        try:
            return frame_at(source, formats, sum(phrase) // 2)
        except subprocess.SubprocessError:
            return None

    result = {}
    workers = min(3, MANAGER.plan().vision_batch)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for (start, end), frame in zip(phrases, pool.map(decode, phrases)):
            key = str(start)
            at = (start + end) // 2
            evidence = {}
            if frame is not None:
                detector.setInputSize((frame.shape[1], frame.shape[0]))
                _, boxes = detector.detect(frame)
                if boxes is not None:
                    faces = [thumbnail(frame, box) for box in sorted(boxes, key=lambda box: box[0])[:3]]
                    evidence.update(photoTimeMs=at, photos=[photo for photo in faces if photo])
            if evidence:
                result[key] = evidence
    return result


if __name__ == "__main__":
    source, model, formats, phrases = sys.argv[1:]
    print(json.dumps(collect(source, model, formats, json.loads(phrases))))
