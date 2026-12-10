"""Measure and gently match the register and pitch span of voiced phrase regions."""

from bisect import bisect_left
from dataclasses import dataclass
from math import log2
from statistics import median, quantiles

from voice_studio.audio.pitch_vdsp import correlate, scores
from voice_studio.audio.speech_intonation import estimate_pitch, python_scores
from voice_studio.audio.voice_character import pcm_samples

RATE = 4_000
DECIMATION = 6
WINDOW = RATE // 20
HOP = RATE * 30 // 1000
MAX_SHIFT_ST = 2.


@dataclass(frozen=True)
class Register:
    """Estimate a phrase's F0 centre and P10–P90 width in semitones."""

    centre: float
    span: float
    points: tuple
    span_reliable: bool

    def evidence(self):
        """Return human-readable measures without the frame track."""
        return {"medianF0Hz": round(2 ** (self.centre / 12), 1),
                "rangeSt": round(self.span, 2), "voicedFrames": len(self.points),
                "rangeReliable": self.span_reliable}


def _reduced(pcm):
    """Decimate PCM and attenuate the slow background before pitch estimation."""
    samples = pcm_samples(pcm)
    reduced = [sum(samples[index:index + DECIMATION]) / DECIMATION
               for index in range(0, len(samples) - DECIMATION + 1, DECIMATION)]
    return [right - .78 * left for left, right in zip(reduced, reduced[1:])]


def _power(frame):
    """Measure mean-square energy at the decimated rate."""
    return sum(value * value for value in frame) / len(frame)


def _bed_pitch(frame, power, source_pitch, score):
    """Refuse periodicities shared with an energetic, time-aligned soundtrack."""
    if _power(frame) < power * .09:
        return False
    pitch = estimate_pitch(frame, RATE, score)
    if not pitch:
        return False
    octaves = log2(pitch / source_pitch)
    return abs(octaves - round(octaves)) < .07


def voiced_points(pcm, background=None):
    """Measure coherent F0 frames as (seconds, absolute semitones), excluding the bed."""
    source = _reduced(pcm)
    bed = _reduced(background) if background is not None else None
    if len(source) < RATE * .65 or (bed is not None and len(source) != len(bed)):
        return ()
    positions = list(range(0, len(source) - WINDOW + 1, HOP))
    powers = [_power(source[start:start + WINDOW]) for start in positions]
    gate = max(52 ** 2, sorted(powers)[len(powers) * 9 // 10] * .055)
    score = scores if correlate() else python_scores
    observations = []
    for start, power in zip(positions, powers, strict=True):
        if power < gate:
            continue
        pitch = estimate_pitch(source[start:start + WINDOW], RATE, score)
        if not pitch or (bed is not None and _bed_pitch(bed[start:start + WINDOW], power, pitch, score)):
            continue
        observations.append(((start + WINDOW // 2) / RATE, 12 * log2(pitch)))
    supported = []
    for index, (time, value) in enumerate(observations):
        near = observations[max(0, index - 2):index + 3]
        if sum(abs(time - other_time) <= .065 and abs(value - other) <= 2.6 for other_time, other in near) >= 3:
            supported.append((time, value))
    return tuple(supported)


def measured_register(pcm, background=None):
    """Read a reliable register and voiced span across a whole phrase."""
    supported = voiced_points(pcm, background)
    duration = len(pcm) / (2 * RATE * DECIMATION)
    if len(supported) < 12 or supported[-1][0] - supported[0][0] < duration * .32:
        return None
    centre = median(value for _, value in supported)
    coherent = tuple(row for row in supported if abs(row[1] - centre) <= 9.)
    if len(coherent) < max(12, len(supported) * .72):
        return None
    values = [value for _, value in coherent]
    deciles = quantiles(values, n=10, method="inclusive")
    thirds = [0, 0, 0]
    for time, _ in coherent:
        thirds[min(2, int(time * 3 / duration))] += 1
    span_reliable = min(thirds) >= 4 and coherent[-1][0] - coherent[0][0] >= duration * .55
    return Register(median(values), deciles[-1] - deciles[0], coherent, span_reliable)


def register_error(reference, candidate):
    """Report independent differences in register and F0 span."""
    return abs(reference.centre - candidate.centre), abs(reference.span - candidate.span)


def register_commands(reference, candidate, duration):
    """Lower or raise the centre and scale excursions while keeping the dub's timing."""
    delta = max(-1.8, min(1.8, reference.centre - candidate.centre))
    scale = 1.
    if reference.span_reliable and candidate.span_reliable and candidate.span >= 1.:
        scale = max(.85, min(1.3, reference.span / candidate.span))
    if abs(delta) < .20 and abs(scale - 1.) < .06:
        return [], 0.
    times = [time for time, _ in candidate.points]
    shifts = []
    commands = []
    for index in range(max(2, round(duration / .05))):
        time = index * .05
        right = bisect_left(times, time)
        neighbors = candidate.points[max(0, right - 1):right + 1]
        at, pitch = min(neighbors, key=lambda row: abs(row[0] - time))
        deviation = pitch - candidate.centre if abs(at - time) <= .09 else 0.
        shift = max(-MAX_SHIFT_ST, min(MAX_SHIFT_ST, delta + deviation * (scale - 1.)))
        shifts.append(abs(shift))
        commands.append(f"{time:.3f} rubberband@prosody pitch {2 ** (shift / 12):.8f};")
    return commands, max(shifts)
