"""Evaluate short dry Russian takes in an isolated GigaAM and Sherpa runtime."""

import json
from pathlib import Path
import sys
import wave

import numpy as np

RATE = 24000
BANDS = (90, 180, 320, 500, 800, 1250, 2000, 3200, 5000, 7000)


def source_pcm(path, start, end):
    """Read one separated mono source window on the video clock in milliseconds."""
    with wave.open(str(path), "rb") as audio:
        if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (RATE, 1, 2):
            raise ValueError("Expected 24 kHz mono reference")
        audio.setpos(start * 24)
        return audio.readframes((end - start) * 24)


def bands(samples):
    """Measure relative energy on active 40 ms frames with a 10 ms hop."""
    frames = np.lib.stride_tricks.sliding_window_view(samples, 960)[::240]
    frames = frames - frames.mean(axis=1, keepdims=True)
    power = np.abs(np.fft.rfft(frames * np.hanning(961)[:-1], 2048)) ** 2
    edges = np.searchsorted(np.fft.rfftfreq(2048, 1 / RATE), BANDS)
    levels = power[:, edges[0]:edges[-1]].sum(axis=1)
    if levels.max() < 1e-5:
        raise ValueError("No reference speech energy")
    active = levels >= max(1e-5, np.percentile(levels, 90) * .18**2)
    profile = power[active].sum(axis=0) / levels[active].sum()
    return np.array([10 * np.log10(profile[left:right].sum() + 1e-10)
                     for left, right in zip(edges, edges[1:])])


def features(encoder, pcm):
    """Compute a unit-normalized speaker vector and the spectral envelope."""
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
    stream = encoder.create_stream()
    stream.accept_waveform(RATE, samples)
    stream.input_finished()
    if not encoder.is_ready(stream):
        raise ValueError("Insufficient speaker evidence")
    vector = np.asarray(encoder.compute(stream), dtype=np.float64)
    norm = np.linalg.norm(vector)
    if not norm > 0:
        raise ValueError("Empty embedding")
    return samples, vector / norm, bands(samples)


def transcript(decoder, samples, path):
    """Band-limit before converting complete 24 kHz utterances to 16 kHz for GigaAM."""
    from voice_studio.speech.gigaam_worker import timed_words

    # Zero padding keeps the two ends separated during Fourier resampling.
    padded = np.pad(samples, (240, 240 + (-len(samples)) % 3))
    count = len(padded) * 2 // 3
    spectrum = np.fft.rfft(padded)[:count // 2 + 1]
    spectrum[-1] = 0
    converted = np.fft.irfft(spectrum, count)[160:-160] * (2 / 3)
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        stream.writeframes(np.rint(converted * 32768).clip(-32768, 32767).astype("<i2").tobytes())
    pieces = decoder.decode(converted.astype(np.float32))
    words = timed_words(pieces, 0, 0, len(converted) // 16)
    return " ".join(word["text"] for word in words)


def evaluate(folder, reference, start, end, count, weights, *models):
    """Load both models once per group. Return measurements in candidate order."""
    from voice_studio.speech.gigaam_worker import Decoder, ort
    from voice_studio.speech.speaker_review import native_embedding_extractor

    ort.disable_telemetry_events()
    encoder = native_embedding_extractor(weights)
    _, voice, envelope = features(encoder, source_pcm(reference, int(start), int(end)))
    decoder = Decoder(*models, 2)
    rows = []
    for index in range(int(count)):
        pcm = (Path(folder) / f"{index}.pcm").read_bytes()
        samples, vector, profile = features(encoder, pcm)
        words = transcript(decoder, samples, Path(folder) / f"{index}.wav")
        rows.append(dict(text=words, cosine=float(voice @ vector),
                         bandErrorDb=float(np.abs(envelope - profile).mean())))
    return rows


if __name__ == "__main__":
    print(json.dumps(evaluate(*sys.argv[1:]), ensure_ascii=False, allow_nan=False))
