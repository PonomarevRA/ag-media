"""Color policy shared by the browser proxy and the technical MP4 renderer."""

import json
import subprocess

from voice_studio.core.analysis_cancel import analysis_check_output

FIELDS = "color_transfer,color_primaries,color_space,color_range"
TRANSFERS = {"smpte2084": "PQ", "arib-std-b67": "HLG"}
UNSUPPORTED = "Для HDR нужен источник BT.2020 с PQ или HLG и сборка FFmpeg с zscale и tonemap."
CONFIRM = "Подтверди преобразование HDR в SDR перед экспортом MP4."
SDR = {"color_transfer": "bt709", "color_primaries": "bt709", "color_space": "bt709", "color_range": "tv"}
# Convert before compositing SDR subtitles. Do not propagate luminance metadata to the SDR output.
TONE_MAP = ("zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=tonemap=hable:desat=2,"
            "zscale=t=bt709:m=bt709:r=limited,format=yuv420p,"
            "sidedata=mode=delete:type=MASTERING_DISPLAY_METADATA,"
            "sidedata=mode=delete:type=CONTENT_LIGHT_LEVEL,")
SDR_TAGS = {
    "color_primaries": ("-color_primaries", {"bt709", "bt470bg", "bt470m", "smpte170m", "smpte240m", "bt2020", "smpte432"}),
    "color_transfer": ("-color_trc", {"bt709", "bt470bg", "bt470m", "smpte170m", "smpte240m", "iec61966-2-1", "bt2020-10", "bt2020-12"}),
    "color_space": ("-colorspace", {"bt709", "bt470bg", "fcc", "smpte170m", "smpte240m", "bt2020nc"}),
    "color_range": ("-color_range", {"tv", "pc"}),
}


def probe_color(source, formats):
    """Inspect the exact real video stream mapped by both FFmpeg commands."""
    try:
        raw = analysis_check_output([
            "ffprobe", "-v", "error", "-protocol_whitelist", "file,pipe", "-format_whitelist", formats,
            "-select_streams", "V:0", "-show_entries", f"stream={FIELDS}", "-of", "json", str(source),
        ], stderr=subprocess.DEVNULL, timeout=8)
        return next(iter(json.loads(raw)["streams"]), {})
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        raise ValueError("Не удалось проверить цветовое пространство видео.") from exc


def tone_map_available():
    """Check the installed FFmpeg build only when a tagged HDR input requires it."""
    try:
        raw = analysis_check_output(["ffmpeg", "-v", "error", "-filters"], timeout=5)
    except (OSError, subprocess.SubprocessError):
        return False
    names = {row.split()[1] for row in raw.splitlines() if len(row.split()) > 1}
    return {b"zscale", b"tonemap", b"sidedata"} <= names


def color_notice(stream):
    """Describe supported HDR conversions and refuse ambiguous wide-gamut sources."""
    transfer = stream.get("color_transfer")
    bt2020 = stream.get("color_primaries") == "bt2020" and stream.get("color_space") == "bt2020nc"
    if transfer in TRANSFERS:
        return {"hdrTransfer": TRANSFERS[transfer], "canToneMap": bt2020 and tone_map_available()}
    wide = stream.get("color_primaries") == "bt2020" or stream.get("color_space") in ("bt2020nc", "bt2020c")
    if wide and transfer in (None, "unknown"):
        return {"canToneMap": False}
    return {}


def render_color(stream, *, tone_map, proxy=False):
    """Return a filter prefix and encoder tags, failing closed before any HDR rendering."""
    notice = color_notice(stream)
    if notice:
        if not notice["canToneMap"]:
            raise ValueError(UNSUPPORTED)
        if tone_map is not True:
            raise ValueError(CONFIRM)
        stream = SDR
    elif proxy and stream.get("color_range") == "pc":
        # Some VP8 decoders assume TV levels even if WebM advertises full range.
        stream = dict(stream, color_range="tv")
    options = []
    for name, (option, allowed) in SDR_TAGS.items():
        if stream.get(name) in allowed:
            options.extend((option, stream[name]))
    return TONE_MAP if notice else "", options
