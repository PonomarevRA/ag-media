"""Local subset of OpenAI Beta Responses video calls. No SDK, network, or agent-provided paths."""

from base64 import b64encode
from fractions import Fraction
from io import BytesIO
import json
from math import isfinite, nextafter
import sqlite3
import struct
import subprocess
import wave

from voice_studio.graph.media_graph_store import checked_source


class UnsupportedRead(ValueError):
    """Only these bounded, source-independent diagnostics may leave the client."""


def _metadata(manifest):
    """Read display dimensions and average FPS from the verified first playable video stream."""
    record = manifest["source"]
    source = checked_source(record)
    raw = subprocess.check_output([
        "ffprobe", "-v", "error", "-protocol_whitelist", "file,pipe",
        "-format_whitelist", "matroska,webm,mov,ogg,avi,mpegts",
        "-show_entries", "stream=codec_type,width,height,avg_frame_rate:stream_disposition=attached_pic:stream_side_data=rotation",
        "-of", "json", str(source),
    ], stderr=subprocess.DEVNULL, timeout=15)
    checked_source(record)
    streams = json.loads(raw)["streams"]
    video = next(row for row in streams if row["codec_type"] == "video"
                 and not row.get("disposition", {}).get("attached_pic"))
    width, height = video["width"], video["height"]
    rotation = next((part["rotation"] for part in video.get("side_data_list", []) if "rotation" in part), 0)
    if rotation % 90:
        raise UnsupportedRead("Only right-angle rotations are supported.")
    if rotation % 180:
        width, height = height, width
    rate = float(Fraction(video["avg_frame_rate"]))
    if not isfinite(rate) or rate <= 0 or min(width, height, manifest["durationMs"]) <= 0:
        raise UnsupportedRead("Source video metadata unavailable.")
    return {"duration_seconds": manifest["durationMs"] / 1000, "source_fps": rate,
            "width": width, "height": height, "has_audio": any(row["codec_type"] == "audio" for row in streams)}


def _milliseconds(value):
    """Require exact millisecond boundaries instead of shifting the requested interval."""
    if type(value) not in (int, float) or not 0 <= value <= 7200:
        raise UnsupportedRead("Use finite source times between 0 and 7200 seconds.")
    result = Fraction(str(value)) * 1000
    if result.denominator != 1:
        raise UnsupportedRead("Use millisecond-aligned times.")
    return int(result)


def _origin(offset, length):
    """Prevent floor(length * fraction) losing a pixel to division roundoff."""
    fraction = offset / length
    return nextafter(fraction, 1) if fraction * length < offset else fraction


def _options(options, manifest):
    """Convert display pixel crop to normalized xywh before proportional resizing."""
    if not isinstance(options, dict) or set(options) - {"fps", "crop", "size"}:
        raise UnsupportedRead("Supply frames.fps with optional crop and size.")
    rate = options.get("fps")
    if type(rate) not in (float, int) or not 0 < rate <= 60:
        raise UnsupportedRead("Use 0 < frames.fps <= 60.")
    region = size = None
    crop = options.get("crop")
    if crop is not None:
        if not isinstance(crop, dict) or set(crop) != {"x", "y", "width", "height"}:
            raise UnsupportedRead("Supply crop x, y, width and height in display pixels.")
        if any(type(value) is not int for value in crop.values()):
            raise UnsupportedRead("Use integer pixel coordinates.")
        width, height = manifest.get("frameSize") or (0, 0)
        left, top = crop["x"], crop["y"]
        right, bottom = left + crop["width"], top + crop["height"]
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise UnsupportedRead("Crop outside the known source display bounds.")
        region = [_origin(left, width), _origin(top, height), crop["width"] / width, crop["height"] / height]
    dimensions = options.get("size")
    if dimensions is not None:
        if not isinstance(dimensions, dict) or set(dimensions) != {"width", "height"}:
            raise UnsupportedRead("Supply size width and height in pixels.")
        size = dimensions["width"], dimensions["height"]
        if not all(type(side) is int and side > 0 for side in size) or not 64 <= max(size) <= 1280:
            raise UnsupportedRead("Use a positive size with longest side 64–1280 pixels.")
    return rate, region, size


def _frames(details, images, start, end, size):
    """Check actual presentation timestamps and requested dimensions before exposing pixels."""
    if details.get("unavailableMs") or not images or len(images) != len(details["samples"]) or len(images) > 32:
        raise UnsupportedRead("Requested frames unavailable.")
    frames = []
    previous = -1
    for index, sample in enumerate(details["samples"]):
        stamp = sample["actualMs"]
        if (sample["imageIndex"] != index or type(stamp) not in (int, float)
                or not start <= stamp < end or stamp <= previous):
            raise UnsupportedRead("No strictly increasing source frame timestamps for this request.")
        previous = stamp
        image = images[index]
        if not image.startswith(b"\x89PNG\r\n\x1a\n") or len(image) < 24:
            raise UnsupportedRead("Invalid image returned by the local decoder.")
        if size and struct.unpack(">II", image[16:24]) != size:
            raise UnsupportedRead("Requested size cannot be produced exactly. Try omitting size.")
        frames.append({"timestamp_seconds": stamp / 1000, "image_url": "data:image/png;base64," +
                       b64encode(image).decode("ascii")})
    return frames


def _read(store, snapshot, manifest, call):
    """Execute a bounded uniform read, returning every requested modality or a diagnostic."""
    modes = call.get("modalities")
    if modes not in (["frames"], ["audio"], ["frames", "audio"], ["audio", "frames"]):
        raise UnsupportedRead("Use frames, audio or both modalities.")
    compression = call.get("compression")
    if compression is not None and (type(compression) not in (int, float) or not 0 <= compression <= 1):
        raise UnsupportedRead("Use compression between zero and one.")
    if "audio" in modes and "frames" in modes and not _metadata(manifest)["has_audio"]:
        modes = ["frames"]
    start = _milliseconds(call.get("start_seconds"))
    end = min(_milliseconds(call.get("end_seconds")), manifest["durationMs"])
    if not 0 < end - start <= 60000 or ("audio" in modes and not 13 <= end - start <= 10000):
        raise UnsupportedRead("Request up to 60 seconds of video or 13–10000 ms with audio.")
    fps, region, size = 1, None, None
    if "frames" in modes:
        fps, region, size = _options(call.get("frames"), manifest)
        if (end - start) * fps > 32000:
            raise UnsupportedRead("Request at most 32 frames. Reduce fps or duration.")
    elif call.get("frames") is not None:
        raise UnsupportedRead("Omit frame options for audio-only reads.")
    from voice_studio.graph.media_video import read_media

    details, images, audio = read_media(store, snapshot, start, end, fps=fps, modalities=modes,
                                        selection="uniform", max_side=max(size) if size else 768, region=region)
    if sum(map(len, images)) + len(audio or b"") > 16 * 1024 * 1024:
        raise UnsupportedRead("Reduce the frame size or interval to fit 16 MiB.")
    output = {}
    if "frames" in modes:
        output["frames"] = _frames(details, images, start, end, size)
    if "audio" in modes:
        with wave.open(BytesIO(audio or b""), "rb") as stream:
            if stream.getnframes() * 80 < stream.getframerate():
                raise UnsupportedRead("Insufficient source audio for the requested interval.")
        output["audio"] = {"start_seconds": call["start_seconds"],
                           "audio_url": "data:audio/wav;base64," + b64encode(audio).decode("ascii")}
    return output


def handle_video_call(store, bindings, call):
    """Return one Beta Responses client input item; bind video IDs to trusted snapshot IDs.

    Pass the model call as a plain dict. Replay it unchanged including server-side
    compression; it does not affect local PNG output. Reject non-client calls and invalid call IDs
    locally. Never pass model-provided filenames, credentials or decoder errors through.
    """
    kind = call.get("type")
    call_id = call.get("call_id")
    if kind not in ("video_metadata_call", "video_read_call") or call.get("execution") != "client":
        raise ValueError("Expected a client video metadata or read call.")
    if not isinstance(call_id, str) or not 1 <= len(call_id) <= 64:
        raise ValueError("Invalid call_id.")
    if call.get("status", "completed") != "completed":
        raise ValueError("Do not process partial requests.")
    response = {"type": kind + "_output", "call_id": call_id, "execution": "client"}
    if kind == "video_read_call":
        response["status"] = "completed"
    try:
        video_id = call.get("video_id")
        if (not isinstance(video_id, str) or not 1 <= len(video_id.encode()) <= 64
                or video_id not in bindings or call.get("file_id") is not None):
            raise UnsupportedRead("Unknown client video.")
        snapshot = bindings[video_id]
        with store.database(snapshot) as database:
            manifest = store.manifest(database)
        if manifest["kind"] != "video":
            raise UnsupportedRead("Video required.")
        if kind == "video_metadata_call":
            response["output"] = _metadata(manifest)
        else:
            response["output"] = _read(store, snapshot, manifest, call)
    except UnsupportedRead as error:
        response["output"] = str(error)
    except (ValueError, KeyError, TypeError, OSError, RuntimeError, StopIteration, ArithmeticError,
            subprocess.SubprocessError, sqlite3.Error, EOFError, wave.Error, struct.error, ImportError):
        response["output"] = "Local media unavailable or unsupported."
    return response
