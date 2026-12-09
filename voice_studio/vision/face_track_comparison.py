"""Measure selected face pairs on the same local video clock without merging tracks."""

from itertools import product
import json
from pathlib import Path
from statistics import median
import subprocess
import sys

from voice_paths import temporary_directory
from voice_studio.core.media_limits import MAX_UPLOAD_BYTES
from voice_studio.vision.character_track_service import _anchor_frames
from voice_studio.vision.face_reid import MIN_MATCH, cosine
from voice_studio.vision.track_clarity_plan import normalized_box, overlap
from voice_studio.vision.video_revolver import VISION, run_worker

MAX_VIEWS = 4
FACE_SCAN_SIDE = 480


def validated_views(views, start, end):
    """Normalize up to four time-coded face selections on a single video track."""
    if not 1 <= len(views) <= MAX_VIEWS:
        raise ValueError("Нужно от одной до четырёх опор с каждой стороны.")
    result = []
    for view in views:
        stamp = view["time_ms"]
        if type(stamp) is not int or not start <= stamp < end:
            raise ValueError("Таймкод опоры вне видеодорожки.")
        box = normalized_box(view["box"])
        if box is None:
            raise ValueError("Некорректная рамка лица.")
        result.append({"requestedMs": stamp, "box": box})
    return result


def compare_face_tracks(file_path, left, right, expected_sha256=None):
    """Decode the selected source frames and compare only the marked portions."""
    from voice_studio.graph.media_graph_ingest import FORMATS, probe_source
    from voice_studio.graph.media_graph_store import identify, signature

    identity = identify(file_path, max_bytes=MAX_UPLOAD_BYTES)
    if expected_sha256 is not None and identity["sha256"] != expected_sha256:
        raise ValueError("SHA-256 исходника не совпадает с указанным.")
    source = Path(identity["path"])
    metadata = probe_source(source)
    stream = next((row for row in metadata["streams"] if row["kind"] == "video"), None)
    if stream is None:
        raise ValueError("В файле нет видеодорожки.")
    if stream.get("width", 0) * stream.get("height", 0) > 67_108_864:
        raise ValueError("Размер видеокадра превышает допустимый.")
    start, end = stream["startMs"], metadata["durationMs"]
    if stream["durationMs"] is not None:
        end = min(end, start + stream["durationMs"])
    sides = {"left": validated_views(left, start, end), "right": validated_views(right, start, end)}

    with temporary_directory() as temporary:
        folder = Path(temporary)
        try:
            attach_frames(source, FORMATS, folder, start, sides)
            (folder / "face-comparison.json").write_text(json.dumps(sides), encoding="utf-8")
            result = run_worker("voice_studio.vision.face_track_comparison", [folder], [VISION], timeout=20)
        except (OSError, subprocess.SubprocessError) as exc:
            raise ValueError("Не удалось сравнить опоры. Проверь FFmpeg и локальную среду зрения.") from exc
    if signature(source) != identity["signature"]:
        raise ValueError("Исходный файл изменился во время проверки лиц.")
    return {"sourceSha256": identity["sha256"], "coordinateSpace": "normalized-oriented-video", **result}


def attach_frames(source, formats, folder, start, sides):
    """Resolve shared requests once and keep the actual presentation time for each view."""
    decoded = {}
    for views in sides.values():
        for row in views:
            stamp = row["requestedMs"]
            if stamp not in decoded:
                frames = _anchor_frames(source, formats, folder, start, stamp, stamp + 1,
                                        max_side=FACE_SCAN_SIDE, prefix=2 * len(decoded))
                decoded[stamp] = frames[0] if frames else (None, None)
            row["timeMs"], row["frame"] = decoded[stamp]


def measure_views(views, images, matcher):
    """Withhold missing, ambiguous and repeated reference frames from the score matrix."""
    seen = set()
    result = []
    for entry in views:
        row = {key: entry[key] for key in ("requestedMs", "timeMs", "box")}
        vector = None
        time = row["timeMs"]
        if time is None:
            row["status"] = "no-frame"
        elif time in seen:
            row["status"] = "duplicate-frame"
        elif matcher is None:
            row["status"] = "model-unavailable"
        else:
            try:
                vector, measured_box = matcher.measure_view(images[entry["frame"]], row["box"])
            except ValueError:
                row["status"] = "unqualified-face"
            else:
                seen.add(time)
                row.update(status="measured", detectedBox=measured_box)
        result.append((row, vector))
    return result


def compare_measurements(left, right):
    """Report cross-frame similarity and separate same-frame geometry without returning vectors."""
    pairs, scores = [], []
    co_visible = 0
    for (i, (a, first)), (j, (b, second)) in product(enumerate(left), enumerate(right)):
        if first is None or second is None:
            continue
        pair = {"leftIndex": i, "rightIndex": j}
        if a["timeMs"] == b["timeMs"]:
            iou = overlap(a["detectedBox"], b["detectedBox"])
            relation = "same-detection" if iou >= .85 else "overlapping-detections"
            if iou <= .20:
                relation = "co-visible-distinct-boxes"
                co_visible += 1
            pair.update(sameFrame=True, relation=relation, iou=round(iou, 4))
        else:
            score = cosine(first, second)
            scores.append(score)
            pair.update(sameFrame=False, score=round(score, 4), aboveThreshold=score >= MIN_MATCH)
        pairs.append(pair)
    partial = any(vector is None for _, vector in (*left, *right))
    status = "partial" if partial else "measured"
    if not scores:
        status = "no-cross-frame-pairs"
    return {
        "status": status, "threshold": MIN_MATCH, "qualifiedPairs": len(scores),
        "aboveThresholdPairs": sum(score >= MIN_MATCH for score in scores),
        "medianScore": round(median(scores), 4) if scores else None,
        "coVisibleDistinctPairs": co_visible,
        "leftViews": [row for row, _ in left], "rightViews": [row for row, _ in right], "pairs": pairs,
    }


def run_decoded(folder):
    """Keep detector crops and face embeddings inside the optional vision worker."""
    import cv2

    from voice_studio.vision.character_face_reidentification import FaceProfileMatcher

    cv2.setNumThreads(2)
    manifest = json.loads((folder / "face-comparison.json").read_text(encoding="utf-8"))
    names = {entry["frame"] for views in manifest.values() for entry in views if entry["frame"] is not None}
    images = {name: cv2.imread(str(folder / name), cv2.IMREAD_COLOR) for name in names}
    if any(image is None for image in images.values()):
        raise ValueError("Could not read a decoded comparison frame.")
    model = None
    reason = None
    if images:
        try:
            model = FaceProfileMatcher((), (), frame_limit=0)
        except ValueError as exc:
            reason = str(exc)
    result = compare_measurements(measure_views(manifest["left"], images, model),
                                  measure_views(manifest["right"], images, model))
    if reason is not None:
        result.update(status="model-unavailable", reason=reason)
    return result


if __name__ == "__main__":
    print(json.dumps(run_decoded(Path(sys.argv[1])), allow_nan=False))
