"""Conservative loudspeaker leakage removal for aligned 16 kHz microphone blocks."""

import numpy as np


_RATE = 16_000
_MAX_DELAY = 3 * _RATE // 10
_FRAME = 80 * _RATE // 1000
_STEP = 10 * _RATE // 1000
_FADE = 4 * _RATE // 1000


def _find_path(mic, spectrum, ref_energy, size, max_lag):
    """Locate a distinct, causal correlation peak. Ignore ambiguous repetitive sounds."""
    y = mic[1:] - 0.9 * mic[:-1]
    scale = np.sqrt(ref_energy * np.dot(y, y))
    if scale == 0:
        return None
    product = spectrum * np.fft.rfft(y, size)
    peaks = np.fft.irfft(product, size)[:max_lag + 1]
    lag = int(np.argmax(np.abs(peaks)))
    peak = peaks[lag]
    if abs(peak) < 0.15 * scale:
        return None
    # Neighbouring samples can belong to the same acoustic path. Competing peaks
    # farther than 2 ms away make the selected delay unreliable.
    peaks[max(0, lag - 32):lag + 33] = 0
    if np.max(np.abs(peaks)) > 0.85 * abs(peak):
        return None
    return lag, np.sign(peak)


def _path_gain(mic, ref, polarity):
    """Estimate signed leakage per frame and reject unsupported or near-end dominated frames."""
    fine = np.arange(0, len(ref), _STEP)
    fine_power = np.add.reduceat(ref * ref, fine)
    fine_mic = np.add.reduceat(mic * mic, fine)
    fine_cross = np.add.reduceat(ref * mic, fine)
    steps = _FRAME // _STEP
    starts = np.arange(0, len(fine), steps)
    power = np.add.reduceat(fine_power, starts)
    mic_power = np.add.reduceat(fine_mic, starts)
    cross = np.add.reduceat(fine_cross, starts)
    gains = np.divide(cross, power, out=np.zeros_like(cross), where=power > 0)
    # A quiet reference or a single shared transient is not proof of acoustic echo.
    valid = (power >= 16 * _FRAME) & (polarity * gains > 0) & (np.abs(gains) <= 2)
    valid &= np.abs(cross) > 0.2 * np.sqrt(power * mic_power)
    if np.count_nonzero(valid[:len(ref) // _FRAME]) < 2:
        return None
    gains[~valid] = 0
    # Refine only where the reference explains virtually all of the mic signal.
    # This follows sudden level changes without fitting the near-end voice to noise.
    gains = np.repeat(gains, steps)[:len(fine)]
    reliable = (gains != 0) & (fine_power >= 16 * _STEP) & (polarity * fine_cross <= 2 * fine_power)
    reliable &= polarity * fine_cross > 0.99 * np.sqrt(fine_power * fine_mic)
    np.divide(fine_cross, fine_power, out=gains, where=reliable)
    return _smooth_gains(gains, len(ref))


def _smooth_gains(gains, length):
    """Interpolate the boundaries of adjacent estimates without shifting timestamps."""
    envelope = np.repeat(gains, _STEP)[:length]
    for index in np.flatnonzero(np.abs(np.diff(gains)) > 0.001):
        edge = (index + 1) * _STEP
        end = min(edge + _FADE, length)
        envelope[edge - _FADE:end] = np.linspace(gains[index], gains[index + 1], end - edge + _FADE)
    return envelope


def cancel_echo(pcm: bytes, reference: bytes) -> bytes:
    """Subtract coherent system audio from aligned PCM16LE mono without shifting the mic clock."""
    if len(pcm) != len(reference) or len(pcm) % 2 or not 4 * _FRAME <= len(pcm) <= 12 * _RATE:
        return pcm
    source = np.frombuffer(reference, dtype="<i2")
    if not source.any():
        return pcm
    mic = np.frombuffer(pcm, dtype="<i2").astype(np.float64)
    ref = source.astype(np.float64)
    ref -= ref.mean()
    # Emphasize transients so a shared low-frequency hum cannot dictate the delay.
    x = ref[1:] - 0.9 * ref[:-1]
    ref_energy = np.dot(x, x)
    max_lag = min(_MAX_DELAY, len(mic) - 2 * _FRAME)
    size = 1 << (len(x) + max_lag - 1).bit_length()
    spectrum = np.fft.rfft(x, size).conj()
    # A second distinct peak in the residual can be a reflection. Require new
    # evidence for it and never keep fitting noise at the same delay.
    previous = None
    for _ in range(2):
        path = _find_path(mic, spectrum, ref_energy, size, max_lag)
        if path is None or path[0] == previous:
            break
        lag, polarity = path
        aligned = ref[:len(ref) - lag]
        gain = _path_gain(mic[lag:], aligned, polarity)
        if gain is None:
            break
        mic[lag:] -= aligned * gain
        previous = lag
    if previous is None:
        return pcm
    np.rint(mic, out=mic)
    np.clip(mic, -32768, 32767, out=mic)
    return mic.astype("<i2").tobytes()
