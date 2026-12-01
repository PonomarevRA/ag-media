"""Estimate the common audio alignment of two camera recordings."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np

RATE = 4000
MIN_OVERLAP_SECONDS = 3
FORMATS = "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,mpegts,mpeg,asf,flv,ogg,wav"


def read_audio(path, start_seconds, seconds):
    """Decode a bounded local mono sample anchored to the requested playback time."""
    raw = subprocess.check_output(
        ["ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe",
         "-format_whitelist", FORMATS, "-ss", str(start_seconds), "-i", str(path),
         "-t", str(seconds), "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(RATE),
         "-af", "aresample=async=1:first_pts=0,highpass=f=140,lowpass=f=1700",
         "-threads", "1", "-f", "s16le", "pipe:1"],
        stderr=subprocess.DEVNULL, timeout=30,
    )
    return np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768


def prefix_sums(signal, start, count):
    """Return sums and squared sums for all overlapping lag slices."""
    end = start + count
    prefix = np.concatenate(([0.0], signal.cumsum()))
    squares = np.concatenate(([0.0], np.square(signal).cumsum()))
    return prefix[end] - prefix[start], squares[end] - squares[start]


def align_audio(reference, candidate, max_offset_seconds, sample_rate=RATE):
    """Rank Pearson correlation over aligned audio overlap for every allowed lag."""
    minimum = max(MIN_OVERLAP_SECONDS * sample_rate, int(.4 * min(len(reference), len(candidate))))
    if min(len(reference), len(candidate)) < minimum:
        return {"status": "insufficient-audio"}
    limit = round(max_offset_seconds * sample_rate)
    lags = np.arange(-limit, limit + 1)
    ref_start = np.maximum(0, -lags)
    cand_start = np.maximum(0, lags)
    overlap = np.minimum(len(reference) - ref_start, len(candidate) - cand_start)
    valid = overlap >= minimum
    lags, ref_start, cand_start, overlap = (array[valid] for array in (lags, ref_start, cand_start, overlap))

    size = 1 << (len(reference) + len(candidate) - 2).bit_length()
    correlation = np.fft.irfft(
        np.fft.rfft(candidate, size) * np.conj(np.fft.rfft(reference, size)), size,
    )[lags % size]
    left, left_squared = prefix_sums(reference, ref_start, overlap)
    right, right_squared = prefix_sums(candidate, cand_start, overlap)
    left_variance = np.maximum(left_squared - left * left / overlap, 0)
    right_variance = np.maximum(right_squared - right * right / overlap, 0)
    denominator = np.sqrt(left_variance * right_variance)
    scores = np.divide(correlation - left * right / overlap, denominator, out=np.zeros_like(correlation),
                       where=denominator > 1e-10)
    scores = np.clip(scores, -1, 1)
    best = int(scores.argmax())
    peak = float(scores[best])
    separated = np.abs(lags - lags[best]) >= .15 * sample_rate
    runner_up = float(scores[separated].max(initial=0))
    metrics = {"correlation": round(peak, 3), "peakMargin": round(peak - runner_up, 3),
               "overlapSeconds": round(overlap[best] / sample_rate, 2)}
    if peak < .30:
        return {"status": "no-match", **metrics}
    if peak - runner_up < .04:
        return {"status": "ambiguous", **metrics}
    return {"status": "estimated", "lagMs": round(1000 * int(lags[best]) / sample_rate), **metrics}


def estimate_video_sync(reference, candidate, reference_start, candidate_start, seconds, max_offset_seconds):
    """Return a candidate timeline shift only when the audio gives an unambiguous estimate."""
    samples = []
    for role, path, start in (("reference", reference, reference_start), ("candidate", candidate, candidate_start)):
        try:
            samples.append(read_audio(path, start, seconds))
        except (OSError, subprocess.SubprocessError):
            return {"status": "audio-unavailable", "source": role}
    result = align_audio(*samples, max_offset_seconds)
    if "lagMs" in result:
        result["candidateOffsetMs"] = round(1000 * (reference_start - candidate_start)) - result.pop("lagMs")
    return result


if __name__ == "__main__":
    reference, candidate, options = sys.argv[1:4]
    result = estimate_video_sync(Path(reference), Path(candidate), **json.loads(options))
    print(json.dumps(result, allow_nan=False))
