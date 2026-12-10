"""Speed up the lead-in of a long dub cue while preserving its ending."""

import re
import subprocess

import numpy as np

from voice_studio.audio.voiced_timing import RATE
from voice_studio.synthesis.dub_pace import articulation_plan
from voice_studio.synthesis.dub_timing import DYNAMIC_TEMPO_MIN_MS, DYNAMIC_TEMPO_MIN_WORDS

FRAMES_PER_MS = RATE // 1000
CLAUSE_BREAK = re.compile(r"[,;:–—.!?…]")


def protected_tail(text, words, duration_ms):
    """Pick a late punctuation-delimited clause, or the final word."""
    first = max(1, len(words) - 4)
    for index in reversed(range(first, len(words) - 1)):
        start = words[index][2]
        if not .55 * duration_ms <= start <= duration_ms - 400:
            continue
        between = text[words[index - 1][-1][1]:words[index][-1][0]]
        if CLAUSE_BREAK.search(between):
            return index
    return len(words) - 1


def quiet_boundary(audio, previous_end_ms, onset_ms):
    """Find a low-energy crossing near the recognized start of the protected part."""
    radius = 8 * FRAMES_PER_MS
    first = max(1000, onset_ms - 110, previous_end_ms - 105) * FRAMES_PER_MS
    last = min(len(audio) - radius, (onset_ms + 25) * FRAMES_PER_MS)
    if first > last:
        return None
    windows = np.lib.stride_tricks.sliding_window_view(audio, 2 * radius)
    centers = np.arange(first, last + 1, 4 * FRAMES_PER_MS)
    levels = np.sqrt(np.mean(windows[centers - radius] ** 2, axis=1))
    frames = audio[:len(audio) // (2 * radius) * (2 * radius)].reshape(-1, 2 * radius)
    loudness = np.percentile(np.sqrt(np.mean(frames ** 2, axis=1)), 75)
    eligible = levels <= min(.025, loudness * .25)
    if not np.any(eligible):
        return None
    # Prefer the recognizer anchor when two equally quiet cuts are available.
    distance = abs(centers - onset_ms * FRAMES_PER_MS) / FRAMES_PER_MS
    score = np.where(eligible, levels + distance * .000035, np.inf)
    return int(centers[np.argmin(score)])


def speed_prefix(audio, speed):
    """Apply the pitch-preserving FFmpeg filter to mono 24 kHz PCM."""
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-f", "f32le", "-ar", str(RATE), "-ac", "1", "-i", "pipe:0",
         "-af", f"atempo={speed}", "-f", "f32le", "pipe:1"],
        input=audio.astype("<f4", copy=False).tobytes(), capture_output=True, timeout=10,
    )
    if result.returncode:
        return audio
    return np.frombuffer(result.stdout, dtype="<f4").copy()


def shorten_speech_runs(prefix, pauses, speed, accelerate):
    """Apply tempo only to sufficiently long speech runs; copy the detected pauses exactly."""
    parts = []
    cursor = 0
    fade_samples = 7 * FRAMES_PER_MS
    for start, end in [*pauses, (len(prefix), len(prefix))]:
        speech = prefix[cursor:start]
        if len(speech) >= .42 * RATE:
            adjusted = accelerate(speech, speed)
            removed = len(speech) - len(adjusted)
            if 0 < removed <= .16 * len(speech) and len(adjusted) > fade_samples and np.isfinite(adjusted).all():
                speech = adjusted.copy()
                speech[-fade_samples:] *= np.linspace(1., 0., fade_samples, dtype=np.float32)
                if cursor:
                    speech[:fade_samples] *= np.linspace(0., 1., fade_samples, dtype=np.float32)
        parts.extend((speech, prefix[start:end]))
        cursor = end
    return np.concatenate(parts)


def shorten_lead_in(audio, text, words, accelerate=speed_prefix):
    """Shorten only a confidently delimited prefix and copy the tail exactly."""
    duration_ms = len(audio) // FRAMES_PER_MS
    if duration_ms < DYNAMIC_TEMPO_MIN_MS or len(words) < DYNAMIC_TEMPO_MIN_WORDS:
        return audio, None
    tail_index = protected_tail(text, words, duration_ms)
    onset = words[tail_index][2]
    cut = quiet_boundary(audio, words[tail_index - 1][3], onset)
    if cut is None:
        return audio, None
    speed, pauses, pace = articulation_plan(audio[:cut], words[:tail_index])
    report = {"prefixSpeed": 1., "pace": pace,
              "protectedTailFromMs": round(cut / FRAMES_PER_MS, 2),
              "protectedTailAfterMs": round(cut / FRAMES_PER_MS, 2),
              "protectedTailText": text[words[tail_index][-1][0]:], "removedFrames": 0}
    if speed < 1.015:
        return audio, kept_tempo(report, "articulation-rate")
    prefix = shorten_speech_runs(audio[:cut], pauses, speed, accelerate)
    removed = cut - len(prefix)
    if removed < 12 * FRAMES_PER_MS:
        return audio, kept_tempo(report, "insufficient-duration-change")
    combined = np.concatenate((prefix, audio[cut:]))
    adjusted_ms = pace["articulationMs"] - removed / FRAMES_PER_MS
    pace["resultArticulationMs"] = round(adjusted_ms, 1)
    if pace["morphemeCount"] is not None:
        pace["resultMorphemesPerSecond"] = round(1000 * pace["morphemeCount"] / adjusted_ms, 2)
    report.update(status="applied", prefixSpeed=speed, protectedTailAfterMs=round(len(prefix) / FRAMES_PER_MS, 2),
                  removedFrames=removed)
    return combined, report


def kept_tempo(report, reason):
    """Publish the measurement without claiming a rejected edit."""
    pace = {key: value for key, value in report["pace"].items() if not key.startswith("result")}
    return {**report, "pace": pace, "status": "kept", "reason": reason, "prefixSpeed": 1.,
            "protectedTailAfterMs": report["protectedTailFromMs"], "removedFrames": 0}
