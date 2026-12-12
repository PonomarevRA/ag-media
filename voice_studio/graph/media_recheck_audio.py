"""Compare measured source tracks on one pinned video or audio clock."""

from array import array
from io import BytesIO
from math import log10, sqrt
import subprocess
import sys
import wave

from voice_studio.graph.media_graph_frame import FRAME_SLOT, time_argument
from voice_studio.graph.media_graph_store import checked_source
from voice_studio.speech.media_transcript import FORMATS

RATE = 16000


def aligned_pcm(source, index, start_ms, duration_ms):
    """Retain leading gaps as silence and use source PTS to realign jumps, up to 10 seconds."""
    command = [
        "ffmpeg", "-v", "error", "-nostdin", "-ss", time_argument(start_ms),
        "-protocol_whitelist", "file,pipe", "-format_whitelist", FORMATS, "-i", str(source),
        "-map", f"0:{index}", "-t", time_argument(duration_ms), "-vn", "-sn",
        "-af", "aresample=16000:async=1:first_pts=0", "-ac", "1", "-f", "s16le", "pipe:1",
    ]
    try:
        return subprocess.run(command, capture_output=True, check=True, timeout=15).stdout
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError("Не удалось извлечь звуковую дорожку.") from error


def as_wav(pcm):
    """Package the aligned mono signed 16-bit samples without changing their level."""
    output = BytesIO()
    with wave.open(output, "wb") as target:
        target.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        target.writeframes(pcm)
    return output.getvalue()


def levels(pcm):
    """Measure whole-window amplitude in dBFS; digital silence has no finite logarithm."""
    samples = array("h", pcm)
    if sys.byteorder != "little":
        samples.byteswap()
    peak = max(abs(min(samples)), abs(max(samples)))
    if not peak:
        return {"rmsDbfs": None, "peakDbfs": None, "silent": True}
    rms = sqrt(sum(value * value for value in samples) / len(samples))
    return {"rmsDbfs": round(20 * log10(rms / 32768), 2),
            "peakDbfs": round(20 * log10(peak / 32768), 2), "silent": False}


def compare_audio(store, snapshot_id, start_ms, end_ms, track_ids, include_audio=True):
    """Resolve 2–4 distinct indexed tracks and return ordered measurements and optional WAVs."""
    if (type(start_ms) is not int or type(end_ms) is not int
            or start_ms < 0 or not 1 <= end_ms - start_ms <= 10000):
        raise ValueError("Укажи интервал от 1 до 10 000 мс.")
    if (not isinstance(track_ids, list) or not 2 <= len(track_ids) <= 4
            or not all(isinstance(item, str) and item for item in track_ids)
            or len(set(track_ids)) != len(track_ids) or type(include_audio) is not bool):
        raise ValueError("Нужны от двух до четырёх разных ID звуковых дорожек.")
    duration = end_ms - start_ms
    indices = []
    for track_id in track_ids:
        meta, _, length, index = store.audio_context(snapshot_id, start_ms, None, duration, track_id)
        if length != duration or type(index) is not int or index < 0 or index in indices:
            raise ValueError("Проверь границы исходника и индексы звуковых дорожек.")
        indices.append(index)

    source = checked_source(meta["source"])
    size = duration * (RATE // 1000) * 2
    tracks, clips = [], []
    if not FRAME_SLOT.acquire(blocking=False):
        raise ValueError("Извлечение из исходника занято другим запросом.")
    try:
        for track_id, index in zip(track_ids, indices):
            raw = aligned_pcm(source, index, start_ms, duration)[:size]
            if not raw:
                raise ValueError("На выбранном интервале нет данных одной из дорожек.")
            pcm = raw.ljust(size, b"\0")
            track = {"trackId": track_id, "streamIndex": index, "tailPaddingSamples": (size - len(raw)) // 2,
                     **levels(pcm)}
            reference = tracks[0]["rmsDbfs"] if tracks else track["rmsDbfs"]
            rms = track["rmsDbfs"]
            track["deltaRmsDb"] = None if reference is None or rms is None else round(rms - reference, 2)
            tracks.append(track)
            if include_audio:
                clips.append(as_wav(pcm))
    finally:
        FRAME_SLOT.release()
    checked_source(meta["source"])
    return {"snapshotId": snapshot_id, "startMs": start_ms, "endMs": end_ms,
            "sampleRateHz": RATE, "channels": 1, "tracks": tracks, "audioIncluded": include_audio,
            "basis": "Source PTS; gaps padded with silence. Full-window RMS relative to first track."}, clips
