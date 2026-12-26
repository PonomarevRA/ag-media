"""Read small, non-destructive waveform and level summaries for listening comparisons."""

from array import array
from functools import lru_cache
from io import BytesIO
from math import log10, sumprod
from pathlib import Path
from stat import S_ISREG
import struct
import wave


_BINS = 384
_MAX_SECONDS = 15 * 60
_MAX_SAMPLES = _MAX_SECONDS * 48_000 * 2
_MAX_HEADER = 256 * 1024
_CENTER_U8 = bytes(range(128, 256)) + bytes(range(128))


def analyze_wav(path: Path) -> dict:
    """
    Measure an existing mono or stereo integer PCM WAV without modifying it.

    Args:
        path: Local source or rendered file with 8, 16, 24 or 32 bits per sample.
    Returns:
        Duration in seconds, 384 peak amplitudes and their maximum relative to
        full scale, plus active RMS in dBFS (None for silence) and the method.
        Each caller owns its result, including the list of peaks.
    Raises:
        ValueError: The file is unreadable, malformed, unsupported, too large
            for a listening preview or changed while it was being measured.
    """
    try:
        result = _measure(path, _revision(path))
    except (OSError, EOFError, wave.Error, struct.error, RuntimeError) as exc:
        raise ValueError("Не удалось прочитать PCM WAV для сравнения.") from exc
    return {**result, "peaks": result["peaks"].copy()}


def _revision(path):
    """
    Identify a regular file at path across edits and atomic replacements.

    Reject non-files with ValueError before opening a possible pipe or device.
    """
    info = path.stat()
    if not S_ISREG(info.st_mode):
        raise ValueError("Для сравнения нужен обычный файл WAV.")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@lru_cache(maxsize=64)
def _measure(path, revision):
    """
    Cache only the finished summary for one path and metadata revision.

    Raise ValueError if the source changes before the scan finishes.
    """
    with path.open("rb") as stream:
        params = _read_header(stream, revision[2])
        peaks, level = _scan(stream, params)
    if _revision(path) != revision:
        raise ValueError("Файл изменился во время анализа.")
    return {
        "duration": params.nframes / params.framerate,
        "peaks": peaks,
        "peak": max(peaks),
        "levelDb": level,
        "method": "active-rms",
    }


def _read_header(stream, size):
    """
    Validate the WAV header, return its parameters and position stream at PCM.

    Bound metadata traversal even if the input contains many empty RIFF chunks.
    Reject inconsistent sizes or excessive work with ValueError before scanning.
    """
    header = BytesIO(stream.read(_MAX_HEADER))
    with wave.open(header, "rb") as audio:
        params = audio.getparams()
        offset = header.tell()
    channels, width, rate, frames = params[:4]
    if channels not in (1, 2) or width not in (1, 2, 3, 4) or not 0 < rate <= 192_000:
        raise ValueError("Для сравнения нужен моно или стерео PCM WAV до 192 кГц.")
    if not 0 < frames <= _MAX_SECONDS * rate or frames * channels > _MAX_SAMPLES:
        raise ValueError("Запись пустая или слишком длинная для сравнения.")
    # wave rounds down partial frames, so check the declared byte count too.
    riff_end = 8 + struct.unpack_from("<I", header.getbuffer(), 4)[0]
    data_size = struct.unpack_from("<I", header.getbuffer(), offset - 4)[0]
    if data_size != frames * channels * width or not offset + data_size <= riff_end <= size:
        raise ValueError("Повреждённый файл WAV.")
    stream.seek(offset)
    return params


def _decode(raw, width):
    """
    Decode complete little-endian samples in raw using width bytes per sample.

    Return signed integers with packed 24-bit PCM left-aligned to 32 bits.
    """
    if width == 1:
        raw = raw.translate(_CENTER_U8)
    elif width == 3:
        padded = bytearray(len(raw) // 3 * 4)
        for index in range(3):
            padded[index + 1::4] = raw[index::3]
        raw, width = padded, 4
    code = {1: "b", 2: "h", 4: "i"}[width]
    return struct.unpack(f"<{len(raw) // width}{code}", raw)


def _scan(stream, params):
    """
    Read the PCM stream in 20 ms windows and return full-scale peaks and dBFS.

    Use the WAV params to group interleaved channels without phase cancellation.
    A short read after header validation raises ValueError.
    """
    channels, width, rate, frames = params[:4]
    scale = 1 << (8 * (4 if width == 3 else width) - 1)
    window = max(1, round(rate / 50))
    powers = array("d")
    bins = min(_BINS, frames)
    peaks = [0] * bins
    for start in range(0, frames, window):
        end = min(start + window, frames)
        size = (end - start) * width * channels
        raw = stream.read(size)
        if len(raw) != size:
            raise ValueError("Неполные данные WAV.")
        samples = _decode(raw, width)
        powers.append(sumprod(samples, samples) / (len(samples) * scale * scale))
        # A display bin and a level window need not end on the same frame.
        pos = start
        while pos < end:
            index = pos * bins // frames
            next_bin = ((index + 1) * frames + bins - 1) // bins
            stop = min(next_bin, end)
            part = samples[(pos - start) * channels:(stop - start) * channels]
            peaks[index] = max(peaks[index], max(part), -min(part))
            pos = stop
    # Repeat samples for clips shorter than the display rather than inserting gaps.
    envelope = [peaks[i * bins // _BINS] / scale for i in range(_BINS)]
    return envelope, _active_level(powers, window, frames)


def _active_level(powers, window, frames):
    """
    Return active RMS in dBFS or None if all window powers are below -60 dBFS.

    Ignore pauses over 30 dB below the strongest window. Weight the final
    partial window by its actual share of the total number of PCM frames.
    """
    gate = max(1e-6, max(powers) * 1e-3)
    total = 0.0
    active = 0
    for index, power in enumerate(powers):
        if power >= gate:
            count = min(window, frames - index * window)
            total += power * count
            active += count
    return 10 * log10(total / active) if active else None
