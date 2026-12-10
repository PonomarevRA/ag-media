"""Find and shorten acoustically stable voiced intervals in 24 kHz speech."""

from dataclasses import dataclass
from math import log2

import numpy as np

from voice_studio.audio.speech_intonation import estimate_pitch

RATE = 24_000
HOP_MS = 5
FRAME_MS = 30
HOP = RATE * HOP_MS // 1000
FRAME = RATE * FRAME_MS // 1000


def frame_features(audio):
    """Return voiced pitch, level and broad spectral envelopes on a 5 ms grid."""
    windows = np.lib.stride_tricks.sliding_window_view(audio, FRAME)[::HOP]
    level = np.sqrt(np.mean(windows ** 2, axis=1))
    reduced = windows.reshape(-1, FRAME // 6, 6).mean(axis=2)
    cutoff = max(.008, float(np.percentile(level, 90)) * .22)
    pitch = np.array([
        (estimate_pitch((row * 32768).tolist(), 4000) or 0) if rms >= cutoff else 0
        for row, rms in zip(reduced, level)
    ])
    bins = np.fft.rfftfreq(1024, 1 / RATE)
    energy = np.abs(np.fft.rfft(windows * np.hanning(FRAME), n=1024, axis=1)) ** 2
    edges = (250, 450, 650, 900, 1200, 1600, 2100, 2800, 3600, 4600)
    bands = np.array([energy[:, (bins >= a) & (bins < b)].sum(axis=1)
                      for a, b in zip(edges, edges[1:])]).T
    mass = np.maximum(bands.sum(axis=1, keepdims=True), 1e-9)
    envelope = np.sqrt(bands / mass)
    return pitch, level, envelope


def sustained_runs(audio):
    """Group adjacent frames only while pitch and spectral transitions remain small."""
    if len(audio) < FRAME + HOP:
        return []
    pitch, level, envelope = frame_features(audio)
    pitch_st = 12 * np.log2(np.maximum(pitch, 1))
    spectral_change = np.linalg.norm(np.diff(envelope, axis=0), axis=1)
    level_change = np.abs(np.diff(20 * np.log10(np.maximum(level, 1e-6))))
    connected = ((pitch[:-1] > 0) & (pitch[1:] > 0)
                 & (np.abs(np.diff(pitch_st)) <= 1.10)
                 & (spectral_change <= .23) & (level_change <= 2.9))
    changes = np.flatnonzero(np.diff(np.r_[False, connected, False].astype(np.int8))).reshape(-1, 2)
    runs = []
    for first, last in changes:
        if (last - first) * HOP_MS < 45:
            continue
        # Use frame centers to avoid including the transition in the outer half-window.
        center_first = int(first) * HOP + FRAME // 2
        center_last = int(last) * HOP + FRAME // 2
        if np.ptp(pitch_st[first:last + 1]) > 5:
            continue
        runs.append((center_first, center_last, float(np.median(pitch[first:last + 1]))))
    return runs


BLEND = round(.016 * RATE)


@dataclass(frozen=True)
class Edit:
    """One splice in original sample coordinates, with its quality measurements."""

    start: int
    shift: int
    score: float
    region_start: int
    region_end: int
    pitch_before_hz: float
    pitch_after_hz: float


def estimate_window_pitch(wave):
    """Measure F0 at a local splice on the same decimated grid as detection."""
    usable = len(wave) // 6 * 6
    reduced = wave[:usable].reshape(-1, 6).mean(axis=1)
    return estimate_pitch((reduced * 32768).tolist(), 4000)


def choose_splice(audio, region, fade, fraction):
    """Find a similar waveform one desired duration ahead, entirely inside the region."""
    beginning, end, pitch = region
    length = end - beginning
    wanted = round(fraction * length)
    radius = round(RATE / pitch * .56)
    shifts = range(max(round(.65 * wanted), wanted - radius),
                   min(round(1.18 * wanted), wanted + radius) + 1)
    matches = []
    for start in range(beginning + round(.30 * length), beginning + round(.48 * length), 24):
        original = audio[start:start + BLEND]
        centered = original - np.mean(original)
        original_power = np.linalg.norm(centered)
        for shift in shifts:
            later = audio[start + shift:start + shift + BLEND]
            centered_later = later - np.mean(later)
            later_power = np.linalg.norm(centered_later)
            ratio = later_power / max(original_power, 1e-9)
            if not .68 <= ratio <= 1.47 or original_power < 1e-8:
                continue
            score = float(np.dot(centered, centered_later) / (original_power * later_power))
            quality = score - .00040 * abs(shift - wanted)
            if score >= .90:
                matches.append((quality, start, shift, score))
    for _, start, shift, score in sorted(matches, reverse=True)[:16]:
        pitches = verified_pitch(audio, start, shift, fade)
        if pitches:
            return Edit(start, shift, score, beginning, end, *pitches)
    return None


def verified_pitch(audio, start, shift, fade):
    """Accept an overlap only when the local fundamental frequency is preserved."""
    first = audio[start:start + BLEND]
    second = audio[start + shift:start + shift + BLEND]
    blended = (1 - fade) * first + fade * second
    context = RATE // 100
    original_pitch = estimate_window_pitch(audio[start - context:start + BLEND + context])
    corrected = np.concatenate((audio[start - context:start], blended,
                                audio[start + shift + BLEND:start + shift + BLEND + context]))
    adjusted_pitch = estimate_window_pitch(corrected)
    if not original_pitch or not adjusted_pitch or abs(12 * log2(adjusted_pitch / original_pitch)) > .6:
        return None
    return original_pitch, adjusted_pitch


def shorten(audio, regions):
    """Return a shortened speech signal, with all unedited samples copied verbatim."""
    if len(audio) < RATE // 2:
        return audio.copy(), []
    fade = (1 - np.cos(np.linspace(0, np.pi, BLEND, dtype=np.float32))) / 2
    edits = []
    for region, fraction in regions:
        edit = choose_splice(audio, region, fade, fraction)
        if edit is None and fraction > .13:
            edit = choose_splice(audio, region, fade, .13)
        if edit is not None:
            edits.append(edit)
    if not edits:
        return audio, []
    parts = []
    cursor = 0
    for edit in edits:
        start, shift = edit.start, edit.shift
        left = audio[start:start + BLEND]
        right = audio[start + shift:start + shift + BLEND]
        parts.extend((audio[cursor:start], (1 - fade) * left + fade * right))
        cursor = start + shift + BLEND
    parts.append(audio[cursor:])
    return np.concatenate(parts), edits
