"""Postprocess emphasis and relative pitch in time-aligned dubbing cues."""

from array import array
from dataclasses import dataclass
from math import log10, sqrt
from statistics import median
from sys import byteorder

from voice_studio.synthesis.dub_register import measured_register, register_commands, register_error
from voice_studio.synthesis.prosody_alignment import (
    RATE, contour_error, measured_contour, preserve_rhythm_gaps, read_pcm, reference_rhythm,
    render_pitch_commands, transfer_intonation, write_pcm,
)


@dataclass(frozen=True)
class CueMeasurement:
    """Speech on the two clocks plus its measured level and contour anchors."""

    cue: dict
    reference: bytes
    dry: bytes
    start_byte: int
    end_byte: int
    level_difference_db: float
    reference_shape: list
    dry_shape: list


def speech_level(pcm):
    """Estimate typical speech level in dBFS from active 20 ms windows."""
    samples = _samples(pcm)
    window_frames = RATE // 50
    levels = []
    for start in range(0, len(samples), window_frames):
        window = samples[start:start + window_frames]
        levels.append(sqrt(sum(value * value for value in window) / len(window)))
    threshold = max(100, max(levels, default=0) * .12)
    active = [level for level in levels if level >= threshold]
    return 20 * log10(median(active) / 32768) if active else None


def level_shape(pcm):
    """Measure three zones relative to the clip's active level, withholding quiet zones."""
    level = speech_level(pcm)
    anchors = []
    frames = len(pcm) // 2
    for index in range(3):
        start, end = (frames * boundary // 3 * 2 for boundary in (index, index + 1))
        zone = speech_level(pcm[start:end])
        anchors.append(None if zone is None or level is None else zone - level)
    return level, anchors


def _samples(pcm):
    """Decode little-endian signed PCM16 on any supported platform."""
    samples = array("h", pcm)
    if byteorder != "little":
        samples.byteswap()
    return samples


def mix_correction(dry, pitched, gains):
    """Apply bounded gain over three anchors, fading both corrections at the cue edges."""
    original, modified = _samples(dry), _samples(pitched)
    frames = len(original)
    fade = min(RATE * .045, (frames - 1) / 2)
    for index, sample in enumerate(original):
        edge = min(1., index / fade, (frames - 1 - index) / fade) if fade > 0 else 0.
        position = max(0., min(2., index * 3 / frames - .5))
        anchor = min(1, int(position))
        fraction = position - anchor
        gain = gains[anchor] * (1 - fraction) + gains[anchor + 1] * fraction
        voice = sample + edge * (modified[index] - sample)
        modified[index] = max(-32768, min(32767, round(voice * 10 ** (edge * gain / 20))))
    if byteorder != "little":
        modified.byteswap()
    return modified.tobytes()


def _register_candidate(reference, dry, candidate, rhythm, background):
    """Require a measurable shift towards the source after the edge fades."""
    target, baseline = measured_register(reference, background), measured_register(dry)
    if target is None or baseline is None:
        return dry, {"status": "skipped", "reason": "insufficient reliable F0 evidence"}
    commands, maximum = register_commands(target, baseline, len(dry) / (RATE * 2))
    evidence = {"basis": "voiced-register-and-span", "sourceRegister": target.evidence(),
                "beforeRegister": baseline.evidence()}
    if not commands:
        return dry, {"status": "skipped", "reason": "register and span already close", **evidence}
    adjusted = render_pitch_commands(candidate, commands)
    if len(adjusted) != len(dry):
        return dry, {"status": "skipped", "reason": "pitch processor changed the sample clock", **evidence}
    adjusted = preserve_rhythm_gaps(adjusted, rhythm["phrases"])
    actual = measured_register(mix_correction(dry, adjusted, (0., 0., 0.)))
    if actual is None:
        return dry, {"status": "skipped", "reason": "could not verify corrected register", **evidence}
    before = register_error(target, baseline)
    after = register_error(target, actual)
    evidence["afterRegister"] = actual.evidence()
    compare_span = target.span_reliable and baseline.span_reliable and actual.span_reliable
    evidence["rangeCompared"] = compare_span
    pair = (before[0], after[0])
    if compare_span:
        pair = (before[0] + .5 * before[1], after[0] + .5 * after[1])
    if pair[0] - pair[1] < .20 or after[0] - before[0] > .40 or (compare_span and after[1] - before[1] > .40):
        return dry, {"status": "skipped", "reason": "no measured register or span improvement", **evidence}
    return adjusted, {"status": "applied", "maxShiftSt": round(maximum, 2), **evidence}


def pitch_candidate(reference, dry, folder, *, background=None):
    """Match measured pitch shape, or use reliable voiced frames when the shape is incomplete."""
    source, candidate, result = (folder / name for name in ("source.wav", "dry.wav", "pitch.wav"))
    write_pcm(source, reference)
    write_pcm(candidate, dry)
    rhythm = reference_rhythm(candidate)
    evidence = transfer_intonation(source, candidate, result, maximum_semitones=2, rhythm=rhythm)
    if evidence["status"] != "applied":
        if evidence["reason"] == "insufficient reliable F0 evidence" and background is not None:
            return _register_candidate(reference, dry, candidate, rhythm, background)
        return dry, evidence
    adjusted = read_pcm(result)
    write_pcm(result, mix_correction(dry, adjusted, (0., 0., 0.)))
    before = contour_error(evidence["source"], evidence["before"])
    after = contour_error(evidence["source"], measured_contour(result))
    if after is None or before - after < .1:
        return dry, {"status": "skipped", "reason": "no measured improvement", "beforeErrorSt": before}
    return adjusted, {"status": "applied", "beforeErrorSt": before, "afterErrorSt": after,
                      "maxShiftSt": max(map(abs, evidence["semitoneCorrections"]))}


def _excerpt(pcm, cue, start_key, end_key):
    """Crop a validated cue span and keep its position on the source clock."""
    start, end = cue[start_key], cue[end_key]
    if not cue["startMs"] <= start < end <= cue["endMs"]:
        raise ValueError("Speech span exceeds its cue.")
    begin, finish = start * (RATE // 1000) * 2, end * (RATE // 1000) * 2
    return pcm[begin:finish], begin, finish


def derive_expression_tracks(source, baseline, cues, folder):
    """Compare level alone with level and F0 from one unchanged synthesis."""
    volume, expression = bytearray(baseline), bytearray(baseline)
    measurements, speakers = [], {}
    for cue in cues:
        reference, _, _ = _excerpt(source, cue, "sourceSpeechStartMs", "sourceSpeechEndMs")
        dry, left, right = _excerpt(baseline, cue, "renderedStartMs", "renderedEndMs")
        ref_level, ref_shape = level_shape(reference)
        dry_level, dry_shape = level_shape(dry)
        if ref_level is None or dry_level is None:
            continue
        difference = ref_level - dry_level
        speakers.setdefault(cue["speaker"], []).append(difference)
        measurements.append(CueMeasurement(cue, reference, dry, left, right, difference, ref_shape, dry_shape))

    rows = []
    for row in measurements:
        cue, dry = row.cue, row.dry
        target = cue["targetText"].rstrip().rstrip('"»”')
        punctuation = target[-1:]
        if punctuation not in ("?", "!"):
            continue
        speaker_levels = speakers[cue["speaker"]]
        phrase_gain = 0.
        # Calibrate each speaker separately to preserve relative emphasis across their cues.
        if len(speaker_levels) > 1:
            phrase_gain = max(-2.5, min(2.5, row.level_difference_db - median(speaker_levels)))
        levels = zip(row.reference_shape, row.dry_shape)
        deltas = [a - b if a is not None and b is not None else 0. for a, b in levels]
        gains = [max(-4., min(4., phrase_gain + max(-2., min(2., delta)))) for delta in deltas]
        # For mixed clauses the cue lacks a verified clause-level boundary on both clocks.
        single_clause = not any(mark in target[:-1] for mark in ".?!") and bool(cue["sourceText"])
        if single_clause:
            pitched, pitch = pitch_candidate(row.reference, dry, folder)
        else:
            pitched, pitch = dry, {"status": "skipped", "reason": "mixed clause boundaries"}
        adjusted = mix_correction(dry, dry, gains)
        volume[row.start_byte:row.end_byte] = adjusted
        expression[row.start_byte:row.end_byte] = mix_correction(dry, pitched, gains)
        _, adjusted_shape = level_shape(adjusted)
        pairs = [(a, b, c) for a, b, c in zip(row.reference_shape, row.dry_shape, adjusted_shape) if None not in (a, b, c)]
        rows.append({"startMs": cue["renderedStartMs"], "endMs": cue["renderedEndMs"],
                     "kind": "question" if punctuation == "?" else "exclamation", "gainsDb": gains,
                     "levelBeforeDb": [a - b for a, b, _ in pairs],
                     "levelAfterDb": [a - c for a, _, c in pairs], "pitch": pitch})
    return volume, expression, rows
