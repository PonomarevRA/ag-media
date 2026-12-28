"""Run face mesh inference once per selected native frame in the optional MediaPipe runtime."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import mediapipe as mp
import numpy as np

from voice_paths import model_path
from voice_studio.mod_runtime import model_resource
from voice_studio.vision.face_motion_geometry import measure_face
from voice_studio.vision.face_motion_tracks import Tracks
from voice_studio.vision.head_pose import head_pose
from voice_studio.vision.track_clarity_plan import overlap
from voice_studio.workers.face_motion_raster import encode_masks


def detector():
    """Use the existing optional YuNet weights to find small faces before measuring a crop."""
    weights = model_resource("vision.faces", "builtin.yunet", model_path("vision", "yunet.onnx"))
    if not weights.is_file():
        return None
    try:
        return cv2.FaceDetectorYN.create(str(weights), "", (320, 320), .77, .3, 100)
    except (cv2.error, AttributeError):
        return None


def proposals(finder, image, region, count):
    """Only measured landmarks can produce a mask. Detection boxes are crop suggestions."""
    height, width = image.shape[:2]
    x, y, w, h = region or (0, 0, 1, 1)
    left, top = round(x * width), round(y * height)
    right, bottom = round((x + w) * width), round((y + h) * height)
    if min(right - left, bottom - top) < 40:
        return
    if finder is not None:
        crop = image[top:bottom, left:right]
        ratio = min(1., 960 / max(crop.shape[:2]))
        scan = cv2.resize(crop, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
        finder.setInputSize((scan.shape[1], scan.shape[0]))
        _, detections = finder.detect(scan)
        if detections is not None:
            for row in sorted(detections, key=lambda d: -d[2] * d[3])[:count + 2]:
                a, b, rw, rh = (float(v) / ratio for v in row[:4])
                if min(rw, rh) < 36:
                    continue
                cx, cy = left + a + rw/2, top + b + rh/2
                radius = max(rw, rh) * .84
                bounds = (max(left, round(cx-radius)), max(top, round(cy-radius)),
                          min(right, round(cx+radius)), min(bottom, round(cy+radius)))
                yield bounds, (left+a, top+b, rw, rh)
    yield (left, top, right, bottom), None


def observations(image, model, finder, request):
    """Map crop points back before measuring and reject duplicate or off-target faces."""
    height, width = image.shape[:2]
    faces = []
    limit = request["maxFaces"]
    for bounds, proposal in proposals(finder, image, request.get("region"), limit):
        if proposal is None and faces:
            break
        x, y, right, bottom = bounds
        if min(right-x, bottom-y) < 40:
            continue
        rgb = cv2.cvtColor(image[y:bottom, x:right], cv2.COLOR_BGR2RGB)
        output = model.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        for i, landmarks in enumerate(output.face_landmarks):
            if len(landmarks) < 468:
                continue
            points = []
            for point in landmarks:
                # An absent score is unknown. Zero explicitly rejects the landmark.
                points.append(SimpleNamespace(
                    x=(x + point.x * (right - x)) / width,
                    y=(y + point.y * (bottom - y)) / height,
                    visibility=getattr(point, "visibility", None),
                    presence=getattr(point, "presence", None),
                ))
            if proposal is not None:
                u, v, w, h = proposal
                if not (u <= points[1].x * width <= u+w and v <= points[1].y * height <= v+h):
                    continue
            matrices = output.facial_transformation_matrixes if _needs_pose(request) else None
            pose = head_pose(matrices[i]) if matrices is not None and i < len(matrices) else None
            face = measure_face(points, width, height, pose, features=request.get("features"),
                                detail=request.get("detail", "polygons"), parts=request.get("parts"))
            if face is None or any(overlap(face["box"], other["box"]) > .48 for other in faces):
                continue
            faces.append(face)
            if len(faces) >= limit:
                return faces
    return faces


def _needs_pose(request):
    """Skip the pose matrix when an agent explicitly asks only for shapes."""
    return not request.get("features") or bool({"face", "eyes", "gaze"}.intersection(request["features"]))


def _saved_frames(folder, frames):
    """Read a bounded selection of lossless frames for manual queries."""
    for frame in frames:
        image = cv2.imread(str(folder / frame["file"]), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Unreadable decoded frame")
        yield frame["timeMs"], image


def _rows(images, request, model, finder, end):
    """Keep motion history across page boundaries, finishing each row at the next actual PTS."""
    tracks = Tracks()
    thumb = None
    row = None
    for stamp, image in images:
        if row is not None:
            row["endMs"] = stamp
            yield row
        current = cv2.resize(image, (32, 24), interpolation=cv2.INTER_AREA)
        cut = thumb is not None and np.mean(cv2.absdiff(current, thumb)) > 42
        thumb = current
        faces = observations(image, model, finder, request)
        previous = {f["trackId"]: f for f in tracks.last_faces}
        tracks.attach(faces, stamp, cut=cut)
        visible = [encode_masks(face, request, previous.get(face["trackId"])) for face in faces]
        row = dict(timeMs=stamp, faces=visible, cut=bool(cut))
        request["analysisHeight"], request["analysisWidth"] = image.shape[:2]
    if row is not None:
        row["endMs"] = end
        yield row


def analyze(folder, request, model, finder):
    """Send whole-video observations to the page store. Only small manual replies use stdout."""
    if "stream" in request:
        from voice_studio.vision.face_motion_store import write_pages
        from voice_studio.workers.face_motion_stream import video_frames

        spec = request["stream"]
        info = spec["info"]
        with video_frames(spec["source"], info) as images:
            rows = _rows(images, request, model, finder, info["endMs"])
            return write_pages(Path(spec["database"]), info, rows)

    images = _saved_frames(folder, request["frames"])
    rows = []
    used = 0
    resume = None
    for row in _rows(images, request, model, finder, request["frames"][-1]["endMs"]):
        used += len(json.dumps(row, allow_nan=False)) + 2
        if used > request["byteLimit"] - 4096:
            if not rows:
                return {"status": "too-large", "frames": []}
            resume = row["timeMs"]
            break
        rows.append(row)
    found = any(row["faces"] for row in rows)
    return dict(status="ok" if found else "no-faces", frames=rows, resumeAtMs=resume,
                analysisWidth=request["analysisWidth"], analysisHeight=request["analysisHeight"])


def main(path):
    """Construct the face model once and retain no images or identities outside the request."""
    cv2.setNumThreads(1)
    request = json.loads(path.read_text(encoding="utf-8"))
    weights = model_resource("vision.gaze", "builtin.mediapipe-face", request["model"])
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(weights), delegate=mp.tasks.BaseOptions.Delegate.CPU),
        num_faces=request["maxFaces"], output_facial_transformation_matrixes=_needs_pose(request))
    try:
        mesh = mp.tasks.vision.FaceLandmarker.create_from_options(options)
    except (OSError, ValueError, RuntimeError):
        return {"status": "unavailable", "reason": "Проверьте модель лица MediaPipe в разделе «Моды и модели».",
                "frames": []}
    with mesh:
        return analyze(path.parent, request, mesh, detector())


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1])), allow_nan=False))
