"""Decode a bounded source interval for one user- or agent-seeded character."""

from bisect import bisect_right
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from typing import Literal, get_args

from voice_paths import temporary_directory
from voice_studio.vision.track_clarity import decode_window
from voice_studio.vision.track_clarity_plan import normalized_box
from voice_studio.vision.video_revolver import VISION, run_worker

MIN_DURATION_MS = 250
MAX_DURATION_MS = 5000
MAX_TRACK_FRAMES = 240
MAX_TRACK_SIDE = 640
ANCHOR_LOOKBACK_MS = (250, 2000)
MAX_DECODE_FRAMES = MAX_TRACK_FRAMES + 65
MAX_PROFILE_VIEWS = 5
MAX_SCAN_FRAMES = 1440
SCAN_SIDE = 320
MIN_SCAN_STEP_MS = 500
ProfileRegion = Literal["left_eye", "right_eye", "mouth", "skin", "beard", "hair", "ears", "outline", "mark"]
WINDOW_REGIONS = ("left_eye", "right_eye", "mouth")


def _anchor_frames(source, formats, folder, stream_start, anchor_ms, end, *, max_side=MAX_TRACK_SIDE, prefix=0):
    """Find the presented anchor frame and keep a lookback for slower or variable-rate video."""
    for attempt, lookback in enumerate(ANCHOR_LOOKBACK_MS):
        start = max(stream_start, anchor_ms - lookback)
        decoded = decode_window(
            source, formats, folder, {"startMs": start, "endMs": end}, prefix + attempt, 20,
            max_side=max_side, max_frames=MAX_DECODE_FRAMES,
        )
        # The displayed frame is the most recent presentation time at or before the selected time.
        seed = bisect_right(decoded, anchor_ms, key=lambda frame: frame[0]) - 1
        if seed >= 0:
            return decoded[seed:]
        if start == stream_start:
            break
    return []


def _track_window(source, formats, stream_start, anchor_ms, end, request):
    """Track decoded frames in the optional vision runtime with bounded input and output."""
    with temporary_directory() as temporary:
        folder = Path(temporary)
        try:
            frames = _anchor_frames(source, formats, folder, stream_start, anchor_ms, end)
            if not frames:
                return {"status": "no-anchor", "stopMs": anchor_ms, "samples": []}
            manifest = {**request, "frames": frames[:MAX_TRACK_FRAMES]}
            (folder / "character.json").write_text(json.dumps(manifest), encoding="utf-8")
            result = run_worker("voice_studio.vision.character_track_service", [folder], [VISION], timeout=25)
        except (OSError, subprocess.SubprocessError) as exc:
            raise ValueError("Не удалось обработать кадры. Проверь FFmpeg и локальную среду компьютерного зрения.") from exc
    if result["status"] == "tracked":
        if len(frames) > MAX_TRACK_FRAMES:
            result.update(status="frame-limit", stopMs=frames[MAX_TRACK_FRAMES][0])
        elif len(frames) == 1:
            result["status"] = "no-followup"
    return {"anchorFrameMs": frames[0][0], **result}


def _feature_regions(regions, anchor, names):
    """Validate optional full-frame masks contained in the character's anchor."""
    if regions is None:
        return {}
    if not isinstance(regions, dict) or set(regions).difference(names):
        raise ValueError("Допустимые области для этого режима — " + ", ".join(names) + ".")
    x, y, w, h = anchor
    result = {}
    for name, values in regions.items():
        region = normalized_box(values)
        if region is None:
            raise ValueError(f"Некорректная рамка {name}.")
        u, v, rw, rh = region
        if u < x or v < y or u + rw > x + w + 1e-6 or v + rh > y + h + 1e-6:
            raise ValueError(f"Рамка {name} должна быть внутри опорной рамки персонажа.")
        result[name] = region
    return result


def _speech_windows(intervals):
    """Reject malformed, unbounded or backward speech intervals before decoding."""
    if intervals is None:
        return []
    if not isinstance(intervals, (tuple, list)) or len(intervals) > 32:
        raise ValueError("Допустимо до 32 интервалов речи.")
    result = []
    for interval in intervals:
        if (not isinstance(interval, (tuple, list)) or len(interval) != 2
                or any(type(stamp) is not int for stamp in interval)
                or not 0 <= interval[0] < interval[1] <= 7_200_000):
            raise ValueError("Интервал речи должен содержать начало и конец в миллисекундах.")
        result.append(tuple(interval))
    merged = []
    for start, end in sorted(result):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def _profile_views(views, start, end):
    """Validate labeled reference boxes on the same source clock as the scan."""
    views = [] if views is None else views
    if not isinstance(views, (list, tuple)) or len(views) > MAX_PROFILE_VIEWS:
        raise ValueError(f"Допустимо до {MAX_PROFILE_VIEWS} дополнительных опор каждого типа.")
    validated = []
    for view in views:
        if not isinstance(view, dict) or type(stamp := view.get("time_ms")) is not int or not start <= stamp < end:
            raise ValueError("Таймкод опоры вне видеодорожки.")
        if (box := normalized_box(view.get("box"))) is None:
            raise ValueError("Некорректная рамка опоры цифрового профиля.")
        regions = _feature_regions(view.get("feature_boxes"), box, get_args(ProfileRegion))
        validated.append((stamp, box, regions))
    return validated


def _scan_source(source, formats, start, end, positive, negative, source_hash, kind):
    """Decode a bounded frame sample with native timestamps and verify appearances in one worker."""
    step = max(MIN_SCAN_STEP_MS, (end - start + MAX_SCAN_FRAMES - 2) // (MAX_SCAN_FRAMES - 1))
    raster_side = 480 if kind == "face" else SCAN_SIDE
    with temporary_directory() as temporary:
        folder = Path(temporary)
        decoded = {}
        try:
            for stamp, _, _ in (*positive, *negative):
                if stamp in decoded:
                    continue
                frames = _anchor_frames(source, formats, folder, start, stamp, stamp + 1,
                                        max_side=raster_side, prefix=2 * (1 + len(decoded)))
                if not frames:
                    raise ValueError(f"Не удалось декодировать опору профиля на {stamp} мс.")
                decoded[stamp] = frames[0]
            measured = [[*decoded[stamp], box] for stamp, box, _ in positive]
            if len({row[0] for row in measured}) != len(measured):
                raise ValueError("Положительные опоры попали в один кадр. Укажи разные кадры персонажа.")
            rejected = [[*decoded[stamp], box] for stamp, box, _ in negative]
            for at, _, box in rejected:
                if any(anchor_at == at and anchor_box == box for anchor_at, _, anchor_box in measured):
                    raise ValueError("Одна рамка не может одновременно быть опорой и контрпримером.")
            frames = decode_window(source, formats, folder, {"startMs": start, "endMs": end}, 0, 95,
                                   max_side=raster_side, max_frames=MAX_SCAN_FRAMES, min_step_ms=step)
            manifest = {"frames": frames, "positive": measured, "negative": rejected, "step_ms": step,
                        "profile_kind": kind, "positive_labels": [regions for _, _, regions in positive],
                        "negative_labels": [regions for _, _, regions in negative]}
            (folder / "character.json").write_text(json.dumps(manifest), encoding="utf-8")
            result = run_worker("voice_studio.vision.character_track_service", [folder], [VISION], timeout=150)
        except (OSError, subprocess.SubprocessError) as exc:
            raise ValueError("Не удалось выполнить поиск по ролику. Проверь FFmpeg и локальную среду зрения.") from exc
    primary_stamp, _, primary_box = measured[0]
    profile_key = sha256(json.dumps(["character-profile/1", kind, source_hash, primary_stamp, primary_box])
                         .encode()).hexdigest()[:24]
    result["profile"] = {"id": profile_key, "kind": kind, "sourceSha256": source_hash,
                         "references": [{"timeMs": stamp, "box": box} for stamp, _, box in measured],
                         "distractors": [{"timeMs": stamp, "box": box} for stamp, _, box in rejected]}
    if "visualFeatures" in result:
        result["profile"]["visualFeatures"] = result.pop("visualFeatures")
    result["scan"].update(startMs=start, endMs=end, firstSampleMs=frames[0][0] if frames else None,
                          lastSampleMs=frames[-1][0] if frames else None)
    return {"anchorFrameMs": measured[0][0], **result}


def track_source_character(file_path, anchor_ms, box, duration_ms, *,
                           feature_boxes=None, speech_intervals_ms=None, head_box=None,
                           search_scope="window", reference_views=None, distractor_views=None,
                           profile_kind="appearance"):
    """Track a local box or search an anchored profile across the source video."""
    from voice_studio.graph.media_graph_ingest import FORMATS, probe_source
    from voice_studio.graph.media_graph_store import identify, signature

    path = Path(file_path).expanduser()
    if not path.is_absolute():
        raise ValueError("Укажи абсолютный путь к локальному видео.")
    if type(anchor_ms) is not int or anchor_ms < 0:
        raise ValueError("Укажи неотрицательный таймкод кадра в миллисекундах.")
    if type(duration_ms) is not int or not MIN_DURATION_MS <= duration_ms <= MAX_DURATION_MS:
        raise ValueError("Длительность трекинга должна быть от 250 до 5000 мс.")
    if search_scope not in {"window", "source"}:
        raise ValueError("Область поиска должна быть window или source.")
    if profile_kind not in {"appearance", "face"} or (search_scope == "window" and profile_kind == "face"):
        raise ValueError("Профиль лица используется при поиске по всему ролику.")
    if search_scope == "window" and (reference_views or distractor_views):
        raise ValueError("Дополнительные опоры используются при поиске по всему ролику.")
    anchor = normalized_box(box)
    if anchor is None:
        raise ValueError("Укажи рамку [x, y, ширина, высота] в пределах кадра, в долях от 0 до 1.")
    region_names = get_args(ProfileRegion) if search_scope == "source" else WINDOW_REGIONS
    regions = _feature_regions(feature_boxes, anchor, region_names)
    if head_box is not None:
        head_box = _feature_regions({"head": head_box}, anchor, ("head",))["head"]
    speech_intervals = _speech_windows(speech_intervals_ms)
    source = path.resolve()
    original = signature(source)
    metadata = probe_source(source)
    stream = next((row for row in metadata["streams"] if row["kind"] == "video"), None)
    if stream is None:
        raise ValueError("В файле нет видеодорожки.")
    if stream.get("width", 0) * stream.get("height", 0) > 67_108_864:
        raise ValueError("Размер кадра превышает допустимый для трекинга.")
    stream_end = metadata["durationMs"]
    if stream["durationMs"] is not None:
        stream_end = min(stream_end, stream["startMs"] + stream["durationMs"])
    if not stream["startMs"] <= anchor_ms < stream_end:
        raise ValueError("Таймкод опорного кадра вне видеодорожки.")

    if search_scope == "source":
        if head_box or speech_intervals:
            raise ValueError("Замеры движения головы, глаз и рта выполняются в коротком трекинге.")
        start = stream["startMs"]
        positive = [(anchor_ms, anchor, regions), *_profile_views(reference_views, start, stream_end)]
        negative = _profile_views(distractor_views, start, stream_end)
        if profile_kind == "face" and any(labels for _, _, labels in (*positive, *negative)):
            raise ValueError("Рамки деталей цифрового профиля доступны в режиме appearance.")
        digest = identify(source)["sha256"]
        result = _scan_source(source, FORMATS, start, stream_end, positive, negative, digest, profile_kind)
        if signature(source) != original:
            raise ValueError("Исходный файл изменился во время трекинга.")
        return {"coordinateSpace": "normalized-oriented-video", "requestedAnchorMs": anchor_ms, **result}

    end = min(stream_end, anchor_ms + duration_ms)
    context = {"coordinateSpace": "normalized-oriented-video", "requestedAnchorMs": anchor_ms,
               "requestedEndMs": anchor_ms + duration_ms, "windowEndMs": end}
    request = {"box": anchor, "regions": regions, "speech_intervals": speech_intervals, "head_box": head_box}
    result = _track_window(source, FORMATS, stream["startMs"], anchor_ms, end, request)
    if signature(source) != original:
        raise ValueError("Исходный файл изменился во время трекинга.")
    return {**context, **result}


def _track_decoded(folder):
    """Read one private manifest and stream frame pixels inside the vision runtime."""
    import cv2

    from voice_studio.vision.character_tracking import track_character_frames

    cv2.setNumThreads(2)
    request = json.loads((folder / "character.json").read_text(encoding="utf-8"))

    def read_image(filename):
        """Read one measured frame or fail without silently skipping a timestamp."""
        image = cv2.imread(str(folder / filename), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Could not read a decoded tracking frame.")
        return image

    def frames():
        """Read frames on demand and surface decode failures instead of jumping the clock."""
        for time_ms, filename in request["frames"]:
            yield time_ms, read_image(filename)

    sequence = frames()
    if "positive" in request:
        from voice_studio.vision.character_reidentification import search_character_frames

        positive = [(stamp, read_image(filename), box) for stamp, filename, box in request["positive"]]
        negative = [(stamp, read_image(filename), box) for stamp, filename, box in request["negative"]]
        return search_character_frames(sequence, positive, negative, step_ms=request["step_ms"],
                                       profile_kind=request["profile_kind"], frame_limit=len(request["frames"]),
                                       positive_labels=request.get("positive_labels"),
                                       negative_labels=request.get("negative_labels"))
    if not request["regions"] and not request["head_box"]:
        return track_character_frames(sequence, request["box"])
    from voice_studio.vision.character_face_signals import FaceSignals

    eyes_and_mouth = FaceSignals(request["box"], request["regions"], request["speech_intervals"], request["head_box"])
    result = track_character_frames(sequence, request["box"], observe=eyes_and_mouth.observe)
    result["faceSignals"] = eyes_and_mouth.result(result.get("gaps", ()))
    return result


if __name__ == "__main__":
    print(json.dumps(_track_decoded(Path(sys.argv[1])), allow_nan=False))
