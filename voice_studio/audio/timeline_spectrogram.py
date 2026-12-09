"""Measure a bounded time-frequency raster from prepared PCM."""

from base64 import b64encode
from subprocess import SubprocessError

from voice_studio.core.analysis_cancel import analysis_check_output


SPECTROGRAM_VERSION = 1
FREQUENCY_BANDS = 64
MAX_COLUMNS = 1024


def measure_spectrogram(wav, source_start_ms, duration_ms, sample_rate):
    """Return log-scaled frequency and intensity, with high frequencies at the top."""
    if duration_ms <= 0:
        return None
    columns = min(MAX_COLUMNS, max(2, (duration_ms + 24) // 25))
    spectrum = (
        f"showspectrumpic=s={columns}x{FREQUENCY_BANDS}:legend=0:orientation=vertical:"
        "color=intensity:saturation=0:scale=log:fscale=log:drange=72,format=gray"
    )
    try:
        pixels = analysis_check_output([
            "ffmpeg", "-nostdin", "-v", "error", "-i", str(wav),
            "-filter_complex_threads", "1", "-lavfi", spectrum,
            "-frames:v", "1", "-threads", "1", "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1",
        ], timeout=60)
    except (OSError, SubprocessError):
        return None
    if len(pixels) != columns * FREQUENCY_BANDS:
        return None
    return {
        "startMs": source_start_ms,
        "durationMs": duration_ms,
        "columns": columns,
        "bands": FREQUENCY_BANDS,
        "maxHz": sample_rate / 2,
        "pixels": b64encode(pixels).decode("ascii"),
    }
