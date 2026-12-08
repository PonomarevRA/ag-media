"""Read bounded timeline peaks from prepared mono PCM."""

from array import array
import sys


ENVELOPE_VERSION = 1
MAX_BINS = 1024


def measure_envelope(audio, source_start_ms):
    """Collect one absolute peak per bin without retaining the whole waveform in memory."""
    samples = audio.getnframes()
    rate = audio.getframerate()
    duration_ms = samples * 1000 // rate
    if (audio.getnchannels(), audio.getsampwidth()) != (1, 2) or duration_ms <= 0:
        return None

    bins = min(samples, MAX_BINS, max(1, (duration_ms + 24) // 25))
    peaks = []
    position = 0
    for index in range(1, bins + 1):
        stop = index * samples // bins
        raw = audio.readframes(stop - position)
        if len(raw) != 2 * (stop - position):
            return None
        values = array("h", raw)
        if sys.byteorder != "little":
            values.byteswap()
        peak = max(max(values), -min(values))
        peaks.append(round(255 * peak / 32768))
        position = stop
    return {"startMs": source_start_ms, "durationMs": duration_ms, "peaks": peaks}
