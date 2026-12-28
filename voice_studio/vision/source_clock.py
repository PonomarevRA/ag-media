"""Strict source clock for bounded native video readers, independent of proxy fps."""
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import json
import subprocess


@dataclass(frozen=True)
class SourceClock:
    """Validated display order. Do not round near a seek boundary or hold the last frame."""

    width: int
    height: int
    count: int
    rate: Fraction
    keys: tuple[int, ...] = ()

    def ordinal(self, millis):
        """Choose the first frame whose presentation timestamp reaches the request."""
        n = millis * self.rate.numerator
        d = 1000 * self.rate.denominator
        index = (n + d - 1) // d
        if 0 <= index < self.count and millis >= 0:
            return index
        return None


def validate(data):
    """Reject rotations, missing packets, rate changes, duplicate PTS and clock drift."""
    stream, = data["streams"]
    rate = Fraction(stream["r_frame_rate"])
    count = int(stream["nb_frames"])
    width, height = stream["width"], stream["height"]
    if (stream["codec_name"] != "h264" or stream["pix_fmt"] != "yuv420p"
            or stream.get("side_data_list") or stream.get("tags", {}).get("rotate")
            or stream["sample_aspect_ratio"] != "1:1" or stream.get("field_order") != "progressive"
            or not 1 <= count <= 18000 or not 1 <= rate <= 60
            or min(width, height) < 2 or width * height > 2560 * 1440
            or float(data["format"]["start_time"]) != 0 or float(stream["start_time"]) != 0
            or rate != Fraction(stream["avg_frame_rate"])):
        raise ValueError("Unsupported native video")
    ticks = 1 / (rate * Fraction(stream["time_base"]))
    packets = sorted(data["packets"], key=lambda packet: packet["pts"])
    stamps = [packet["pts"] for packet in packets]
    if (ticks.denominator != 1 or len(stamps) != count
            or any(stamp != i * ticks.numerator for i, stamp in enumerate(stamps))):
        raise ValueError("Nonuniform presentation timestamps")
    keys = []
    for index, packet in enumerate(packets):
        flags = packet.get("flags", "")
        if "K" in flags and "D" not in flags and "C" not in flags:
            keys.append(index)
    return SourceClock(width, height, count, rate, tuple(keys))


@lru_cache(maxsize=4)
def probe(source, formats, identity):
    """Cache only clock metadata. The key includes the current file identity."""
    data = subprocess.check_output([
        "ffprobe", "-v", "error", "-protocol_whitelist", "file,pipe", "-format_whitelist", formats,
        "-select_streams", "V:0", "-read_intervals", "%+#18001", "-show_entries",
        "format=start_time:stream=width,height,codec_name,nb_frames,pix_fmt,field_order,"
        "sample_aspect_ratio,r_frame_rate,avg_frame_rate,start_time,time_base:"
        "stream_side_data:stream_tags=rotate:packet=pts,flags", "-of", "json", source,
    ], stderr=subprocess.DEVNULL, timeout=4)
    return validate(json.loads(data))
