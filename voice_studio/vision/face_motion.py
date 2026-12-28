"""On-demand face contours for a bounded interval on the original presentation clock."""

from bisect import bisect_right
import json
from pathlib import Path
import subprocess
from typing import Literal, get_args

from voice_paths import temporary_directory
from voice_studio.core.analysis_cancel import check_cancelled, run_analysis_process
from voice_studio.core.media_source import FORMATS, probe_source
from voice_studio.core.optional_runtime import runtime_environment
from voice_studio.core.worker_process import worker_command
from voice_studio.graph.media_graph_store import signature, verified_digest
from voice_studio.mod_runtime import worker_environment
from voice_studio.vision.face_motion_features import FEATURES, mask_parts
from voice_studio.vision.face_motion_store import pending_store
from voice_studio.vision.person_layers import EYES_MODEL, MEDIAPIPE_INSTALL, mediapipe_interpreter, person_slot
from voice_studio.vision.track_clarity import decode_window
from voice_studio.vision.track_clarity_plan import normalized_box

Part = Literal["face", "lips", "mouth", "leftEye", "rightEye", "leftIris", "rightIris"]
Detail = Literal["polygons", "metrics", "png", "motion_png"]
MAX_FRAMES = 90
MAX_FACES = 4
MAX_WINDOW_MS = 3000
MAX_SIDE = 1536
MAX_PAYLOAD = 3 * 1024 * 1024
PARTS = get_args(Part)


def validate_options(options, *, allow_long=False):
    """Apply the same strict limits to JSON uploads and typed agent calls before decoding."""
    if not isinstance(options, dict) or "startMs" not in options:
        raise ValueError("Укажите начало фрагмента в миллисекундах.")
    fields = {"startMs": (0, 7_200_000), "durationMs": (1, 7_200_000 if allow_long else MAX_WINDOW_MS),
              "maxFrames": (1, MAX_FRAMES), "maxFaces": (1, MAX_FACES)}
    if options.keys() - fields.keys() - {"detail", "parts", "region", "features"}:
        raise ValueError("Неизвестный параметр масок лица.")
    result = {"durationMs": 1000, "maxFaces": 3, "maxFrames": MAX_FRAMES, "detail": "polygons", **options}
    for name, (low, high) in fields.items():
        value = result[name]
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"Параметр {name} должен быть целым числом от {low} до {high}.")
    if result["detail"] not in get_args(Detail):
        raise ValueError("Выберите polygons, metrics, png или motion_png.")
    parts = result.get("parts", list(PARTS))
    if (not isinstance(parts, list) or not 1 <= len(parts) <= len(PARTS)
            or any(key not in PARTS for key in parts) or len(set(parts)) != len(parts)):
        raise ValueError("Перечислите нужные области лица без повторов.")
    features = result.get("features", list(FEATURES))
    if (not isinstance(features, list) or not 1 <= len(features) <= len(FEATURES)
            or any(name not in FEATURES for name in features) or len(set(features)) != len(features)):
        raise ValueError("Перечислите признаки лица без повторов.")
    result["parts"] = mask_parts(features, parts)
    if result.get("region") is not None:
        region = normalized_box(result["region"])
        if (not region or min(region[2:]) < .01 or sum(result["region"][::2]) > 1
                or sum(result["region"][1::2]) > 1):
            raise ValueError("Нужна рамка [x, y, ширина, высота] внутри кадра, в долях от 0 до 1.")
    return result


def _video_window(metadata, start, duration):
    """Clip to the actual video stream, excluding any leading or trailing audio."""
    video = next((row for row in metadata["streams"] if row["kind"] == "video"), None)
    if video is None:
        raise ValueError("В файле нет видеодорожки.")
    if not 0 < video["width"] * video["height"] <= 33_554_432 or max(video["width"], video["height"]) > 8192:
        raise ValueError("Размер кадра вне допустимого диапазона.")
    end = metadata["durationMs"]
    if video["durationMs"] is not None:
        end = min(end, video["startMs"] + video["durationMs"])
    if not video["startMs"] <= start < end:
        raise ValueError("Таймкод вне видеодорожки.")
    return video, min(start + duration, end)


def _held_frame(source, work, origin, right):
    """Find the last image before a gap without buffering a long or dense preceding shot."""
    span = 1000
    candidate = None
    while right > origin:
        check_cancelled()
        left = max(origin, right - span)
        rows = decode_window(source, FORMATS, work, {"startMs": left, "endMs": right},
                             1, 15, max_side=MAX_SIDE, max_frames=8, playback_clock=True)
        if not rows:
            right = left
            span *= 4
            continue
        stamp, name = rows[-1]
        if len(rows) < 8:
            return stamp, name
        # The small probe filled up. Preserve its last frame and bisect the remaining gap.
        (work / name).replace(work / "held.png")
        candidate = stamp, "held.png"
        origin = stamp + 1
        span = max(1, (right - origin) // 2)
    return candidate


def read_frames(source, work, origin, start, end, limit):
    """Include the frame visible at start and one look-ahead PTS for lossless pagination."""
    # FFmpeg's input seek would discard the frame spanning a non-aligned playhead.
    left = max(origin, start - 100)
    frames = decode_window(source, FORMATS, work, {"startMs": left, "endMs": end},
                           0, 30, max_side=MAX_SIDE, max_frames=limit + 32, playback_clock=True)
    saturated = len(frames) == limit + 32
    pos = bisect_right(frames, start, key=lambda item: item[0]) - 1
    if pos < 0 and left > origin:
        # Sparse video can hold one image for seconds. Do not invent a frame at the cursor.
        earlier = _held_frame(source, work, origin, left)
        if earlier is not None:
            frames.insert(0, earlier)
            pos = 0
    if pos < 0:
        raise ValueError("Не найден кадр в выбранной позиции.")
    page = frames[pos:pos + limit]
    if saturated and pos + limit >= len(frames):
        raise ValueError("Слишком высокая частота кадров для этого интервала.")
    resume = frames[pos + limit][0] if pos + limit < len(frames) else None
    return [{"timeMs": ts, "endMs": page[i + 1][0] if i + 1 < len(page) else resume or end,
             "file": name} for i, (ts, name) in enumerate(page)], resume


def infer(work, request, python, runtime, *, byte_limit=MAX_PAYLOAD):
    """Use the managed MediaPipe worker and its memory reservation only for explicit requests."""
    stream = request.get("stream")
    # The model is loaded once per upload. Cancellation still interrupts the process group.
    timeout = 180 + stream["info"]["endMs"] / 50 if stream else 75
    args = work / "motion.json"
    payload = {**request, "model": str(EYES_MODEL), "byteLimit": byte_limit}
    args.write_text(json.dumps(payload), encoding="utf-8")
    env = worker_environment()
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    if runtime:
        env = runtime_environment(runtime, env)
    command = worker_command(python, "voice_studio.workers.face_motion_worker", args)
    process = run_analysis_process(command, env=env, capture_output=True, timeout=timeout, check=True)
    if len(process.stdout) > byte_limit:
        raise ValueError("Для точных масок сократите число кадров или областей лица.")
    return json.loads(process.stdout)


def _header(video, start, end, spec):
    """Use a common coordinate convention for downloaded files, pages and inline requests."""
    return dict(startMs=start, endMs=end, requestedEndMs=end, width=video["width"], height=video["height"],
                detail=spec["detail"], parts=spec["parts"], region=spec.get("region"),
                features=spec.get("features", list(FEATURES)),
                coordinates="oriented-frame-normalized, origin top-left, +x right, +y down, screen sides",
                basis="MediaPipe Face Landmarker, estimated contours and gaze, not calibrated fixation")


def measure_video(file_path, options, *, allow_long=False, byte_limit=MAX_PAYLOAD):
    """Read one page. A longer MCP interval still decodes and returns a bounded number of frames."""
    spec = validate_options(options, allow_long=allow_long)
    path = Path(file_path).expanduser()
    if not path.is_absolute():
        raise ValueError("Укажите абсолютный путь к локальному видео.")
    source = path.resolve()
    before = tuple(signature(source))
    python, runtime = mediapipe_interpreter()
    if python is None:
        return {"status": "unavailable", "reason": MEDIAPIPE_INSTALL, "frames": []}
    with person_slot(), temporary_directory() as folder:
        work = Path(folder)
        start = spec["startMs"]
        video, end = _video_window(probe_source(source), start, spec["durationMs"])
        try:
            frames, resume = read_frames(source, work, video["startMs"], start, end, spec["maxFrames"])
            request = dict(spec, frames=frames, width=video["width"], height=video["height"])
            result = infer(work, request, python, runtime, byte_limit=byte_limit)
        except subprocess.TimeoutExpired as exc:
            raise ValueError("Истекло время обработки. Выберите более короткий фрагмент.") from exc
        except (subprocess.CalledProcessError, OSError) as exc:
            raise ValueError("Не удалось измерить лицо. Проверьте FFmpeg, MediaPipe и доступную память.") from exc
        if tuple(signature(source)) != before:
            raise ValueError("Видео изменилось во время обработки.")
        if result["status"] == "unavailable":
            return result
        if result["status"] == "too-large":
            raise ValueError("Сократите число запрошенных областей для PNG.")
        resume = result.pop("resumeAtMs", None) or resume
        digest = verified_digest(source, before)
    return {**_header(video, start, end, spec), **result, "schema": "face-motion/v1", "sourceDigest": digest,
            "endMs": resume or end, "nextStartMs": resume,
            "trackScope": "contiguous observations within this page only"}


def _stream_video(source, metadata, root):
    """Write all measurements privately and publish only a small seekable manifest after success."""
    stream = next((s for s in metadata["streams"] if s["kind"] == "video"), None)
    if not stream or not stream.get("width") or not stream.get("height"):
        raise ValueError("Не удалось определить размер видеокадра.")
    start = stream["startMs"]
    video, end = _video_window(metadata, start, metadata["durationMs"])
    python, runtime = mediapipe_interpreter()
    if python is None:
        raise ValueError(MEDIAPIPE_INSTALL)
    spec = dict(maxFaces=3, detail="polygons", parts=list(PARTS), width=video["width"], height=video["height"])
    scale = min(1., MAX_SIDE / max(video["width"], video["height"]))
    before = tuple(signature(source))
    info = _header(video, start, end, spec)
    info.update(analysisWidth=max(1, round(video["width"] * scale)),
                analysisHeight=max(1, round(video["height"] * scale)),
                trackScope="contiguous measurements across pages of this video",
                sourceDigest=verified_digest(source, before))
    with person_slot(), temporary_directory() as folder, pending_store(root) as (handle, database):
        spec["stream"] = dict(source=str(source.resolve()), database=str(database.resolve()), info=info)
        result = infer(Path(folder), spec, python, runtime)
        check_cancelled()
        if tuple(signature(source)) != before:
            raise ValueError("Видео изменилось во время обработки.")
        if result.get("schema") != "face-motion/paged-v1":
            raise ValueError(result.get("reason", "Не удалось завершить анализ контуров."))
    return {**result, "handle": handle}


def preview_contours(source, metadata, root):
    """Keep an optional layer failure local and propagate explicit user cancellation."""
    try:
        return _stream_video(Path(source), metadata, root)
    except ValueError as exc:
        reason = str(exc)
    except (OSError, subprocess.SubprocessError):
        reason = "Не удалось построить контуры. Проверьте место на диске и локальную модель MediaPipe."
    return {"status": "unavailable", "reason": reason, "frames": []}
