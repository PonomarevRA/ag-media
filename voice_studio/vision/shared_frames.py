"""Request-local frame store for repeated analysis of short constant-rate video."""
import json
import os
import shutil
import subprocess
from fractions import Fraction
from time import perf_counter

from voice_studio.core.analysis_cancel import analysis_check_output
from voice_studio.inference_pilot import enabled, event
from voice_studio.synthesis.engines import ffmpeg

GIB = 1024 ** 3
CAP = 4 * GIB
FIELDS = ("width", "height", "pix_fmt", "color_space", "color_range", "color_transfer",
          "color_primaries", "sample_aspect_ratio", "r_frame_rate")


def probe(path, formats, packets=False):
    """Read metadata first so a long clip never triggers unbounded packet collection."""
    args = ["ffprobe", "-v", "error", "-protocol_whitelist", "file,pipe",
            "-format_whitelist", formats, "-select_streams", "V:0"]
    if packets:
        args += ["-read_intervals", "%+#18001", "-show_entries", "packet=pts_time"]
    else:
        args += ["-show_streams", "-show_entries", "format=start_time:format_tags=AG_SOURCE_DURATION"]
    raw = analysis_check_output([*args, "-of", "json", str(path)], stderr=subprocess.DEVNULL, timeout=15)
    data = json.loads(raw)
    if packets:
        return sorted(float(p["pts_time"]) for p in data["packets"])
    stream, = data["streams"]
    if float(data["format"]["start_time"]) != 0 or float(stream["start_time"]) != 0:
        raise ValueError("nonzero origin")
    if stream.get("codec_name") == "rawvideo":
        stream["source_duration"] = data["format"].get("tags", {}).get("AG_SOURCE_DURATION")
    return stream


def plan(stream, free):
    """Restrict raw storage to unrotated 8-bit clips on a known frame clock."""
    width, height = stream["width"], stream["height"]
    frames = int(stream["nb_frames"])
    rate = Fraction(stream["r_frame_rate"])
    if (stream["codec_name"] not in ("h264", "hevc", "av1", "vp9")
            or stream["pix_fmt"] != "yuv420p" or stream["sample_aspect_ratio"] != "1:1"
            or stream.get("side_data_list") or stream.get("tags", {}).get("rotate")
            or not 1 <= frames <= 18000 or min(width, height) < 2 or width % 2 or height % 2
            or not 1 <= rate <= 60 or rate != Fraction(stream["avg_frame_rate"])
            or abs(float(stream["duration"]) - frames / rate) > 0.00001):
        raise ValueError("unsupported format or clock")
    limit = width * height * 3 // 2 * frames + 16 * 1024 ** 2
    if limit > CAP or free < limit + CAP:
        raise ValueError("insufficient budget")
    return frames, float(rate), limit


def verify_clock(points, frames, rate, tolerance):
    """Reject partial, duplicate or variable-rate packets before changing inputs."""
    if len(points) != frames or any(not abs(p - i / rate) <= tolerance for i, p in enumerate(points)):
        raise ValueError("packet timestamps changed")


def shared_frames(source, work, formats):
    """Decode video once. Keep audio and cache identity attached to the original upload."""
    if not enabled() or os.getenv("AG_MEDIA_SHARED_DECODE") != "1":
        return source
    from voice_studio.vision.geometry_reuse import frame_directory, remember_shared

    started = perf_counter()
    work = frame_directory(source, work)
    target = work / "shared-frames.mkv"
    try:
        stream = probe(source, formats)
        frames, rate, limit = plan(stream, shutil.disk_usage(work).free)
        points = probe(source, formats, True)
        verify_clock(points, frames, rate, 0.000001)
        ffmpeg(["-xerror", "-protocol_whitelist", "file,pipe", "-format_whitelist", formats,
                "-i", str(source), "-map", "0:V:0", "-an", "-sn", "-map_metadata", "-1",
                "-metadata", f"AG_SOURCE_DURATION={stream['duration']}",
                "-c:v", "rawvideo", "-pix_fmt", "yuv420p", "-fps_mode", "passthrough",
                "-threads:v", "2", "-fs", str(limit), "-f", "matroska", str(target)], timeout=60)
        output = probe(target, formats)
        if output.get("source_duration") != stream["duration"]:
            raise ValueError("lost source clock")
        if any(output.get(k) != stream.get(k) for k in FIELDS) or target.stat().st_size > limit:
            raise ValueError("frame properties changed")
        verify_clock(probe(target, formats, True), frames, rate, 0.000501)
        # Both origins and the full packet clock were verified above. The audio may end later.
        video_end_ms = round(float(stream["duration"]) * 1000)
        remember_shared(source, target, points, size=(output["width"], output["height"]),
                        video_end_ms=video_end_ms)
        event("shared_decode", frames=frames, size=target.stat().st_size, seconds=perf_counter()-started)
        return target
    except (OSError, ValueError, LookupError, TypeError, ArithmeticError, subprocess.SubprocessError) as exc:
        event("decode_fallback", reason=type(exc).__name__)
        return source
    finally:
        from voice_studio.runtime_policy import span
        span("shared-decode", started, perf_counter())
