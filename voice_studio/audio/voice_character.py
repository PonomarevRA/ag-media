"""Measure acoustic voice characteristics independently of speaker identity."""

from array import array
from cmath import exp
from functools import lru_cache
from math import cos, log10, log2, pi
from statistics import median
import sys

from voice_studio.audio.speech_intonation import estimate_pitch, python_scores

RATE = 24_000
FRAME_MS = 20
FRAME_SAMPLES = RATE * FRAME_MS // 1000
FFT_SIZE = 512


def pcm_samples(pcm):
    """Read mono PCM16 from the Studio's little-endian reference audio."""
    samples = array("h", pcm)
    if sys.byteorder != "little":
        samples.byteswap()
    return samples


def dbfs(power):
    """Convert a mean-square PCM value to a bounded digital level."""
    return round(10 * log10(max(1., power) / 32768**2), 1)


def signal_summary(samples):
    """Return level evidence, clipping and a bounded set of active 20 ms frames."""
    if not samples:
        raise ValueError("Incomplete reference PCM")
    levels = []
    clipped = 0
    for start in range(0, len(samples), FRAME_SAMPLES):
        frame = samples[start:start + FRAME_SAMPLES]
        power = 0
        for sample in frame:
            power += sample * sample
            clipped += int(abs(sample) >= 32760)
        levels.append(dbfs(power / len(frame)))
    ordered = sorted(levels)
    loud, quiet = (ordered[part * (len(ordered) - 1) // 10] for part in (9, 1))
    threshold = max(-53, min(-32, loud - 18))
    active = [index for index, level in enumerate(levels) if level >= threshold]
    duration = len(samples) * 1000 // RATE
    return {
        "durationMs": duration, "activeMs": min(duration, len(active) * FRAME_MS),
        "speechDbfs": loud, "quietDbfs": quiet, "clippedFraction": clipped / len(samples),
    }, levels, threshold, active


def sample_positions(items, limit):
    """Sample uniformly from the active intervals without overweighting long clips."""
    if len(items) <= limit:
        return items
    return [items[round(i * (len(items) - 1) / (limit - 1))] for i in range(limit)]


@lru_cache(maxsize=1)
def spectrum_tables():
    """Cache the window and radix-2 FFT coefficients for one fixed frame size."""
    width = FFT_SIZE.bit_length() - 1
    order = [int(f"{index:0{width}b}"[::-1], 2) for index in range(FFT_SIZE)]
    taper = [.5 - .5 * cos(2 * pi * index / (FFT_SIZE - 1)) for index in range(FFT_SIZE)]
    roots = [exp(-2j * pi * index / FFT_SIZE) for index in range(FFT_SIZE // 2)]
    return order, taper, roots


def brightness(frame):
    """Return spectral energy at 1–5 kHz relative to 50–1000 Hz, in decibels."""
    order, taper, roots = spectrum_tables()
    center = sum(frame) / FFT_SIZE
    spectrum = [(frame[i] - center) * taper[i] for i in order]
    size = 2
    while size <= FFT_SIZE:
        half = size // 2
        stride = FFT_SIZE // size
        for start in range(0, FFT_SIZE, size):
            for j in range(half):
                k = start + j
                term = roots[j * stride] * spectrum[k + half]
                value = spectrum[k]
                spectrum[k], spectrum[k + half] = value + term, value - term
        size *= 2
    boundary = (1000 * FFT_SIZE + RATE - 1) // RATE
    high = (5000 * FFT_SIZE + RATE - 1) // RATE
    low_power = sum(abs(value) ** 2 for value in spectrum[2:boundary])
    high_power = sum(abs(value) ** 2 for value in spectrum[boundary:high])
    return 10 * log10(max(1., high_power) / max(1., low_power))


def characterize(samples, active):
    """Measure register, periodicity and spectral balance on bounded active speech."""
    measurements = []
    positions = sample_positions(active, 44)
    for index in positions:
        center = index * FRAME_SAMPLES + FRAME_SAMPLES // 2
        if center < 540 or center + 540 > len(samples):
            continue
        frame = samples[center - 540:center + 540]
        reduced = [sum(frame[i:i + 6]) / 6 for i in range(0, len(frame), 6)]
        frequency = estimate_pitch(reduced, 4000)
        if frequency is None:
            continue
        lag = round(4000 / frequency)
        correlation = max(python_scores(reduced, max(2, lag - 1), lag + 1))
        measurements.append((center, frequency, correlation))
    if len(measurements) < 6:
        return None
    reliable = [frequency for _, frequency, score in measurements if score >= .78]
    anchor = median(reliable or [frequency for _, frequency, _ in measurements])
    # Ignore isolated octave jumps and suppress a profile when the voiced band is ambiguous.
    band = [row for row in measurements if abs(log2(row[1] / anchor)) <= .55]
    if len(band) < max(6, .27 * len(positions), .64 * len(measurements)):
        return None
    balance = [brightness(samples[center - FFT_SIZE // 2:center + FFT_SIZE // 2])
               for center, _, _ in sample_positions(band, 12)]
    frequencies = sorted(frequency for _, frequency, _ in band)
    low, high = (frequencies[i * (len(frequencies) - 1) // 10] for i in (1, 9))
    return {
        "medianF0Hz": round(median(frequencies), 1),
        "f0RangeSemitones": round(12 * log2(high / low), 1),
        "periodicity": round(median(row[2] for row in band), 3),
        "spectralBalanceDb": round(median(balance), 1),
        "voicedFrames": len(band),
    }


def summarize_character(takes):
    """Pool equally by accepted recording and expose support for the acoustic profile."""
    rows = [take["voiceCharacter"] for take in takes if take.get("voiceCharacter")]
    if not rows:
        return None
    summary = {key: round(median(row[key] for row in rows), digits)
               for key, digits in (("medianF0Hz", 1), ("f0RangeSemitones", 1),
                                   ("periodicity", 3), ("spectralBalanceDb", 1))}
    f0 = summary["medianF0Hz"]
    summary["register"] = "low" if f0 < 145 else "high" if f0 >= 220 else "middle"
    summary["takeCount"] = len(rows)
    return summary
