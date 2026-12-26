"""Local media formats, playback-clock metadata and bounded FFmpeg input windows."""

from decimal import Decimal, InvalidOperation
import json
import os
from pathlib import Path
import subprocess

from voice_studio.core.analysis_cancel import analysis_check_output, check_cancelled
from voice_studio.core.media_limits import MAX_SOURCE_MS

FORMATS = "wav,matroska,webm,mov,mp3,ogg,flac,aac,aiff,avi,mpegts"
LOCAL_FORMATS = ("-protocol_whitelist", "file,pipe", "-format_whitelist", FORMATS)
MAX_DURATION_MS = MAX_SOURCE_MS
SPEECH_WINDOW_MS = 120_000


def input_window(source, start, end):
    """Select an accurate decoded interval on the container playback clock."""
    return [*LOCAL_FORMATS, "-ss", f"{start / 1000:.3f}",
            "-t", f"{(end - start) / 1000:.3f}", "-i", str(source)]


def milliseconds(value):
    """Convert finite container seconds to playback milliseconds, without float drift."""
    try:
        number = Decimal(str(value))
        return round(number * 1000) if number.is_finite() else None
    except InvalidOperation:
        return None


def stream_labels(row):
    """Keep bounded display labels and declared HDR transfer information for graph readers."""
    tags = row.get("tags") or {}
    result = {}
    name = tags.get("title") or tags.get("handler_name")
    if isinstance(name, str):
        name = " ".join(name[:256].split())
        if name and name not in {"SoundHandler", "VideoHandler"}:
            result["trackName"] = name[:96]
    language = tags.get("language")
    if isinstance(language, str) and language.isalpha() and 2 <= len(language) <= 3 and language != "und":
        result["language"] = language
    transfer = row.get("color_transfer")
    if transfer in ("smpte2084", "arib-std-b67"):
        result["hdrTransfer"] = "PQ" if transfer == "smpte2084" else "HLG"
    return result


def validate_fragment_tail(source):
    """Reject a dangling movie fragment even when ffprobe reports a playable prefix."""
    pending = False
    with source.open("rb", buffering=0) as stream:
        end = os.fstat(stream.fileno()).st_size
        offset = 0
        # Skip payloads, including the entire mdat of ordinary non-fragmented movies.
        for index in range(65_536):
            if offset >= end:
                break
            if index % 256 == 0:
                check_cancelled()
            stream.seek(offset)
            header = stream.read(8)
            if len(header) < 8:
                break
            kind = header[4:]
            if kind == b"moof":
                if pending:
                    break
                pending = True
            length = int.from_bytes(header[:4], "big")
            header_size = 8
            if length == 1:
                header_size = 16
                length = int.from_bytes(stream.read(8), "big")
            elif length == 0:
                length = end - offset
            if length < header_size or offset + length > end:
                break
            if kind == b"mdat" and length > header_size:
                pending = False
            offset += length
        else:
            # An unscanned suffix is not by itself evidence of corruption.
            return
    if pending:
        raise ValueError("Последний фрагмент MP4 не завершён. Проверь исходную запись.")


def _playback_streams(rows, origin):
    """Keep playable tracks in source order and express offsets on the playback clock."""
    streams = []
    for row in rows:
        kind = row.get("codec_type")
        flags = row.get("disposition", {})
        if kind not in {"audio", "video"} or flags.get("attached_pic") or flags.get("timed_thumbnails"):
            continue
        start = milliseconds(row.get("start_time"))
        start = max(0, start - origin) if start is not None else 0
        length = milliseconds(row.get("duration"))
        stream = {"index": row["index"], "kind": kind, "startMs": start, "durationMs": length}
        stream.update(stream_labels(row))
        width, height = row.get("width"), row.get("height")
        if kind == "video" and width and height:
            rotation = next((part["rotation"] for part in row.get("side_data_list", []) if "rotation" in part), 0)
            if rotation % 180:
                width, height = height, width
            stream.update(width=width, height=height)
        streams.append(stream)
    return streams


def _read_metadata(source, timeout):
    """Run one bounded local probe and keep raw stderr out of Studio errors."""
    try:
        return analysis_check_output(
            ["ffprobe", "-v", "error", *LOCAL_FORMATS, "-show_entries",
             "format=format_name,start_time,duration:stream=index,codec_type,start_time,duration,width,height,color_transfer:"
             "stream_tags=title,handler_name,language:stream_disposition=attached_pic,timed_thumbnails:stream_side_data=rotation",
             "-of", "json", str(source)],
            stderr=subprocess.DEVNULL, timeout=min(15, max(.001, timeout)),
        )
    except FileNotFoundError as exc:
        raise ValueError("ffprobe не найден в PATH процесса AG Media. Установи FFmpeg и перезапусти Studio или MCP.") from exc
    except subprocess.TimeoutExpired as exc:
        raise ValueError("ffprobe не успел прочитать параметры медиафайла.") from exc
    except subprocess.CalledProcessError as exc:
        raise ValueError("ffprobe запустился, но не прочитал медиафайл. Проверь формат и целостность файла.") from exc
    except OSError as exc:
        raise ValueError("Не удалось запустить ffprobe. Проверь доступ к исполняемому файлу.") from exc


def probe_source(source, *, timeout=15):
    """Normalize duration, orientation and timing without loading the analysis pipeline."""
    source = Path(source)
    if not source.is_absolute() or not source.is_file():
        raise ValueError("Укажи абсолютный путь к локальному медиафайлу.")
    raw = _read_metadata(source, timeout)
    try:
        info = json.loads(raw)
        container = info.get("format", {})
        origin = milliseconds(container.get("start_time")) or 0
        streams = _playback_streams(info.get("streams", []), origin)
        duration = milliseconds(container.get("duration"))
        if duration is not None and 0 < origin < duration and "matroska" in container.get("format_name", "").split(","):
            # Matroska segment durations are on the container clock, including a positive origin.
            duration -= origin
        if duration is None:
            duration = max((row["startMs"] + (row["durationMs"] or 0) for row in streams), default=0)
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError("ffprobe вернул некорректные параметры медиафайла.") from exc
    if "mov" in (container.get("format_name") or "").split(","):
        validate_fragment_tail(source)
    audio = next((row for row in streams if row["kind"] == "audio"), None)
    video = next((row for row in streams if row["kind"] == "video"), None)
    if not (audio or video):
        raise ValueError("В файле нет дорожек видео или звука.")
    if not 1 <= duration <= MAX_DURATION_MS:
        raise ValueError("Граф поддерживает локальные файлы длительностью до двух часов.")
    return {"kind": "video" if video else "audio", "durationMs": duration,
            "hasAudio": audio is not None, "streams": streams}
