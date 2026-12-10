"""Build and apply a bounded local prosody correction on the fitted dub clock."""

from array import array
from dataclasses import dataclass
from math import cos, pi
from pathlib import Path
import subprocess
from statistics import median
import sys

from voice_studio.prosody.anchor_matrix import compare_blocks, compare_units, timed_units
from voice_studio.speech.recognition import MODEL, RECOVERY_MODEL, SMALL_MODEL, ready, run_whisper
from voice_studio.synthesis.dub_register import voiced_points
from voice_studio.synthesis.engines import ffmpeg
from voice_studio.synthesis.expressive_dub import speech_level
from voice_studio.synthesis.prosody_alignment import RATE, render_pitch_commands, write_pcm

MIN_MS = 440
MAX_MS = 24_000
STEP_MS = 20
NEIGHBORS = 2
MAX_RADIUS_MS = 390
MAX_PITCH_ST = 1.5
MAX_GAIN_DB = 2.5
FRAMES_PER_MS = RATE // 1000


@dataclass(frozen=True)
class Correction:
    """One soft adjustment and its support in target-clip milliseconds."""

    start: int
    center: int
    end: int
    pitch: float
    gain: float


def _word_pass(pcm, folder, stem, language, text, model):
    """Obtain conservative Whisper token timings, without supplying the script as a prompt."""
    original, decoded = (folder / f"{stem}-{part}.wav" for part in ("24k", "16k"))
    write_pcm(original, pcm)
    ffmpeg(["-i", str(original), "-ar", "16000", "-c:a", "pcm_s16le", str(decoded)], timeout=20)
    options = ["-sow", "-ml", "1"]
    if language == "ja":
        options.append("-ojf")
    result, = run_whisper([(decoded, folder / f"{stem}-words")], language, options, model, 4, 30, 3)
    return timed_units(result["transcription"], text, language, len(pcm) // (2 * FRAMES_PER_MS))


def speech_matrix(source, candidate, folder, source_language, dub_language, source_text, dub_text, *,
                  semantics=None, block_plan=None):
    """Recognize only bounded cues and return an inspectable matrix of timed intersections."""
    if not ready(SMALL_MODEL) and not ready(MODEL):
        return {"status": "recognizer-unavailable"}
    model = SMALL_MODEL if ready(SMALL_MODEL) else MODEL
    first = _word_pass(source, folder, "matrix-source", source_language, source_text, model)
    second = _word_pass(candidate, folder, "matrix-output", dub_language, dub_text, model)
    if block_plan is not None:
        matrix = compare_blocks(first, second, block_plan, source_language, dub_language)
        return {"status": "matched" if matrix["anchors"] else "no-timed-blocks",
                "timingBasis": "whisper-timed-blocks", **matrix}
    matrix = compare_units(first, second)
    has_phonetic_pair = any(item["basis"] == "phonetic-spelling" for item in matrix["anchors"])
    if not has_phonetic_pair and source_language == "ja" and second and ready(RECOVERY_MODEL):
        retried = _word_pass(source, folder, "matrix-source", source_language, source_text, RECOVERY_MODEL)
        recovered = compare_units(retried, second)
        if recovered["cells"] or not matrix["rows"]:
            first = retried
    meaning, semantic_status = semantics.match(first, second) if semantics is not None else (set(), "disabled")
    matrix = compare_units(first, second, meaning)
    basis = "whisper-timed-words"
    return {"status": "matched" if matrix["anchors"] else "no-reliable-anchors", "timingBasis": basis,
            "semanticEvidence": semantic_status, **matrix}


def _level_at(pcm, center_ms):
    """Measure local speech level around the anchor in dBFS."""
    start = max(0, center_ms - 65) * 2 * FRAMES_PER_MS
    stop = (center_ms + 65) * 2 * FRAMES_PER_MS
    return speech_level(pcm[start:stop])


def _pitch_at(track, word, *, verify_at=None):
    """Find a supported voiced point near the word midpoint and its relative F0."""
    center = (word["startMs"] + word["endMs"]) // 2 if verify_at is None else verify_at
    if len(track) < 6:
        return center, None
    points = [(round(time * 1000), semitones) for time, semitones in track
              if word["startMs"] <= time * 1000 < word["endMs"]]
    if len(points) < 3:
        return center, None
    time, _ = min(points, key=lambda point: abs(point[0] - center))
    if verify_at is not None and abs(time - verify_at) > 45:
        return center, None
    local = [pitch for position, pitch in points if abs(position - time) <= 80]
    if len(local) < 3 or max(local) - min(local) > 5.:
        return center, None
    return time, median(local) - median(pitch for _, pitch in track)


def _delta(source, current, bound):
    """Correct part of a measured residual and abstain on missing evidence."""
    if source is None or current is None:
        return 0.
    return max(-bound, min(bound, .65 * (source - current)))


def corrections(source, candidate, matrix, *, background=None):
    """Map pairwise residuals to supports spanning at most two nearby target nodes."""
    first = voiced_points(source, background)
    second = voiced_points(candidate)
    source_level, candidate_level = speech_level(source), speech_level(candidate)
    columns = matrix["columns"]
    duration_ms = len(candidate) // (2 * FRAMES_PER_MS)
    result, measured = [], []
    for pair in matrix["anchors"]:
        left = matrix["rows"][pair["row"]]
        column = pair["column"]
        right = columns[column]
        source_time, source_pitch = _pitch_at(first, left)
        center, candidate_pitch = _pitch_at(second, right)
        pitch = _delta(source_pitch, candidate_pitch, MAX_PITCH_ST)
        gain = 0.
        if source_level is not None and candidate_level is not None:
            sl, dl = _level_at(source, source_time), _level_at(candidate, center)
            if sl is not None and dl is not None:
                gain = _delta(sl - source_level, dl - candidate_level, MAX_GAIN_DB)
        start = max(0, columns[max(0, column - NEIGHBORS)]["startMs"], center - MAX_RADIUS_MS)
        end = min(duration_ms, columns[min(len(columns) - 1, column + NEIGHBORS)]["endMs"],
                  center + MAX_RADIUS_MS)
        if min(center - start, end - center) < 2 * STEP_MS:
            continue
        result.append(Correction(start, center, end, pitch, gain))
        measured.append({**pair, "sourcePointMs": source_time, "dubPointMs": center, "startMs": start, "endMs": end,
                         "sourcePitchSt": source_pitch, "beforePitchSt": candidate_pitch,
                         "plannedPitchSt": round(pitch, 3), "plannedGainDb": round(gain, 3)})
    return result, measured


def _weight(anchor, time):
    """Ease each correction from and back to zero independently on both sides."""
    if not anchor.start < time < anchor.end:
        return 0.
    if time <= anchor.center:
        progress = (time - anchor.start) / (anchor.center - anchor.start)
    else:
        progress = (anchor.end - time) / (anchor.end - anchor.center)
    return (1 - cos(pi * progress)) / 2


def correction_curve(anchors, duration_ms):
    """Return raised-cosine corrections sampled on a 20 ms grid."""
    result = []
    for time in range(0, duration_ms + STEP_MS, STEP_MS):
        pitch = gain = overlap = 0.
        for anchor in anchors:
            weight = _weight(anchor, time)
            pitch += weight * anchor.pitch
            gain += weight * anchor.gain
            overlap += weight
        scale = max(1., overlap)
        result.append((time, pitch / scale, gain / scale))
    return result


def _pitch_render(base, folder, curve):
    """Render a local pitch trial and reject sample-clock changes."""
    if max(abs(pitch) for _, pitch, _ in curve) < .12:
        return base, {"status": "no-measurable-change"}
    path = folder / "local-pitch.wav"
    write_pcm(path, base)
    commands = [f"{time / 1000:.3f} rubberband@prosody pitch {2 ** (pitch / 12):.8f};"
                for time, pitch, _ in curve]
    adjusted = render_pitch_commands(path, commands)
    if len(adjusted) != len(base):
        return base, {"status": "clock-mismatch"}
    return adjusted, {"status": "trial"}


def _verify_render(adjusted, matrix, measured):
    """Measure the final waveform at paired anchors, including the edge fades."""
    actual = voiced_points(adjusted)
    before, after = [], []
    for item in measured:
        word = matrix["columns"][item["column"]]
        _, measured_pitch = _pitch_at(actual, word, verify_at=item["dubPointMs"])
        if item["sourcePitchSt"] is None or item["beforePitchSt"] is None:
            continue
        if measured_pitch is None:
            return {"status": "verification-lost-voicing"}
        before.append(abs(item["sourcePitchSt"] - item["beforePitchSt"]))
        after.append(abs(item["sourcePitchSt"] - measured_pitch))
    if not before or sum(before) - sum(after) < .10 * len(before) or max(b - a for a, b in zip(before, after)) > .35:
        return {"status": "no-measured-improvement"}
    return {"status": "applied", "beforeErrorSt": round(sum(before) / len(before), 3),
            "afterErrorSt": round(sum(after) / len(after), 3)}


def _samples(pcm):
    """Decode little-endian portable PCM16."""
    data = array("h", pcm)
    if sys.byteorder != "little":
        data.byteswap()
    return data


def _render_curve(original, pitched, anchors, curve):
    """Render exact-length PCM with original samples outside local supports and in quiet frames."""
    dry = _samples(original)
    modified = _samples(pitched)
    step = STEP_MS * FRAMES_PER_MS
    peak = max(map(abs, modified))
    headroom = 32767 / peak if peak else 1.
    gains = [min(headroom, 10 ** (gain / 20)) if gain > 0 else 10 ** (gain / 20) for _, _, gain in curve]
    # Crossfade only near support edges. Keep existing pauses and artifacts outside the window unchanged.
    supports = []
    for anchor in sorted(anchors, key=lambda item: item.start):
        start, end = anchor.start * FRAMES_PER_MS, anchor.end * FRAMES_PER_MS
        if supports and start < supports[-1][1]:
            supports[-1][1] = max(end, supports[-1][1])
        else:
            supports.append([start, end])
    for begin, end in supports:
        for start in range(begin // step * step, end, step):
            first, finish = max(start, begin), min(start + step, end)
            if max(map(abs, dry[first:finish]), default=0) < 100:
                continue
            pivot = start // step
            gain_step = (gains[pivot + 1] - gains[pivot]) / step
            for index in range(first, finish):
                edge = min(index - begin, end - index)
                gain = gains[pivot] + gain_step * (index - start)
                wet = min(1., edge / (FRAMES_PER_MS * 30))
                value = (dry[index] + wet * (modified[index] - dry[index])) * gain
                dry[index] = max(-32768, min(32767, round(value)))
    if sys.byteorder != "little":
        dry.byteswap()
    return dry.tobytes()


def shape_local_prosody(source, candidate, folder, *, source_language, dub_language,
                        source_text="", dub_text="", background=None, semantics=None, block_plan=None):
    """Transfer verified local relative F0 and level, preserving the fitted sample clock."""
    durations = [len(pcm) // (2 * FRAMES_PER_MS) for pcm in (source, candidate)]
    if min(durations) < MIN_MS or max(durations) > MAX_MS:
        return candidate, {"status": "outside-supported-duration"}
    try:
        matrix = speech_matrix(source, candidate, Path(folder), source_language, dub_language, source_text,
                               dub_text, semantics=semantics, block_plan=block_plan)
    except (OSError, ValueError, subprocess.SubprocessError):
        return candidate, {"status": "timing-unavailable"}
    if matrix["status"] != "matched":
        return candidate, matrix
    anchors, measured = corrections(source, candidate, matrix, background=background)
    if not anchors:
        return candidate, {**matrix, "status": "no-usable-local-measurements"}
    curve = correction_curve(anchors, durations[1])
    try:
        pitched, pitch = _pitch_render(candidate, Path(folder), curve)
    except (OSError, ValueError, subprocess.SubprocessError):
        pitched, pitch = candidate, {"status": "filter-unavailable"}
    adjusted = _render_curve(candidate, pitched, anchors, curve)
    if pitch["status"] == "trial":
        pitch = _verify_render(adjusted, matrix, measured)
        if pitch["status"] != "applied":
            adjusted = _render_curve(candidate, candidate, anchors, curve)
    report = {**matrix, "status": "applied" if adjusted != candidate else "no-measured-change", "pitch": pitch,
              "measurements": measured,
              "plannedCurve": [[time, round(st, 3), round(db, 3)] for time, st, db in curve]}
    return adjusted, report
