"""Build a local A/B/C listening pack from one fitted dub and an isolated source stem."""

import argparse
from array import array
from hashlib import sha256
import json
from math import log10, sqrt
from pathlib import Path
from secrets import SystemRandom
from statistics import median
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voice_studio.audio.dub_eq import match_loudness, render_eq
from voice_studio.audio.pauses import quiet_spans
from voice_studio.audio.speech_cuts import plan_excerpts
from voice_studio.synthesis.dub_phrase_prosody import render_phrase_prosody
from voice_studio.synthesis.dub_acoustics import periodic_grain, phonation_profile, transfer_pause
from voice_studio.synthesis.expressive_dub import derive_expression_tracks
from voice_studio.synthesis.prosody_alignment import RATE, read_pcm, write_pcm

SAMPLES_PER_MS = RATE // 1000
GRAIN_WINDOW_MS = 640
GRAIN_DEPTH = .16


def byte_index(ms):
    """Map source-clock milliseconds to a PCM16 byte offset."""
    return ms * SAMPLES_PER_MS * 2


def cue_intervals(report, frames):
    """Read ordered source cues and require their clock to match the fitted dub."""
    duration = report.get("durationMs")
    if type(duration) is not int or not 0 < duration <= 900_000 or duration * SAMPLES_PER_MS != frames:
        raise ValueError("The report and the fitted dub have different durations.")
    previous = 0
    intervals = []
    for cue in report["cues"]:
        start, end = cue["startMs"], cue["endMs"]
        if type(start) is not int or type(end) is not int or not previous <= start < end <= duration:
            raise ValueError("The report contains an invalid or overlapping source cue.")
        intervals.append((start, end))
        previous = end
    if not intervals:
        raise ValueError("The report contains no cues.")
    return intervals


def aligned_source(pcm, length, offset):
    """Place the decoded reference stem on the same start and length as the dub."""
    shift = byte_index(offset)
    shifted = bytes(shift) + pcm if shift >= 0 else pcm[-shift:]
    if abs(len(shifted) - length) > byte_index(1000):
        raise ValueError("The source stem does not match the dub clock.")
    return shifted[:length].ljust(length, b"\0")


def roughness(pcm):
    """Return the lower-quartile HNR proxy in dB when the interval has voiced evidence."""
    profile = phonation_profile(pcm)
    return profile["lowerHnrProxyDb"] if profile else None


def apply_grain(original, candidate, start_ms):
    """Gently alter isolated voiced windows only when periodicity approaches the source."""
    result = bytearray(candidate)
    changes = []
    window = byte_index(GRAIN_WINDOW_MS)
    for left in range(0, len(candidate), window):
        right = min(left + window, len(candidate))
        if right - left < byte_index(350):
            continue
        dry, reference = candidate[left:right], original[left:right]
        processed = periodic_grain(dry, reference, GRAIN_DEPTH)
        if processed == dry:
            continue
        target, before, after = roughness(reference), roughness(dry), roughness(processed)
        if None in (target, before, after) or abs(after - target) > abs(before - target) - .1:
            continue
        result[left:right] = processed
        changes.append({"startMs": start_ms + left // byte_index(1), "endMs": start_ms + right // byte_index(1),
                        "sourceHnrProxyDb": target, "beforeHnrProxyDb": before, "afterHnrProxyDb": after})
    return result, changes


def derive_tracks(source, baseline, intervals, folder):
    """Produce independent timing and roughness variants from the same unmodified PCM."""
    timing, grain = bytearray(baseline), bytearray(baseline)
    pause_changes, grain_changes = [], []
    source_file, candidate_file = folder / "source-slot.wav", folder / "candidate-slot.wav"
    for start, end in intervals:
        left, right = byte_index(start), byte_index(end)
        original, candidate = source[left:right], baseline[left:right]
        write_pcm(source_file, original)
        write_pcm(candidate_file, candidate)
        adjusted, pause = transfer_pause(source_file, candidate_file, min_reference_pause_ms=80)
        if pause:
            timing[left:right] = adjusted
            pause_changes.append({"cueStartMs": start, **pause})
        adjusted, changes = apply_grain(original, candidate, start)
        if changes:
            grain[left:right] = adjusted
            grain_changes.extend(changes)
    if not pause_changes or not grain_changes:
        raise ValueError(f"Insufficient comparison evidence: {len(pause_changes)} matched pauses, {len(grain_changes)} voiced windows.")
    if len(timing) != len(baseline) or len(grain) != len(baseline):
        raise ValueError("Postprocessing changed the source clock.")
    return timing, grain, pause_changes, grain_changes


def audition_samples(pcm):
    """Read portable PCM16 and estimate typical level on active 40 ms windows."""
    samples = array("h", pcm)
    if sys.byteorder != "little":
        samples.byteswap()
    frame = 40 * SAMPLES_PER_MS
    levels = []
    for index in range(0, len(samples), frame):
        window = samples[index:index + frame]
        levels.append(sqrt(sum(value * value for value in window) / len(window)))
    peak = max(map(abs, samples))
    threshold = max(100, max(levels) * .06)
    active = [level for level in levels if level >= threshold]
    if not active:
        raise ValueError("A comparison track has no audible speech.")
    return samples, median(active), peak


def level_match(items, *, shared_synthesis_gain=False):
    """Match active RMS with headroom, optionally holding the three variants to the same gain."""
    measured = {key: audition_samples(pcm) for key, pcm in items.items()}
    ceiling = 32767 * 10 ** (-1 / 20)
    target = min(32767 * 10 ** (-22 / 20), *(ceiling * rms / peak for _, rms, peak in measured.values()))
    shared_gain = min(target / measured["baseline"][1],
                      *(ceiling / peak for key, (_, _, peak) in measured.items() if key != "original"))
    adjusted, gains = {}, {}
    for key, (samples, rms, _) in measured.items():
        gain = shared_gain if shared_synthesis_gain and key != "original" else target / rms
        scaled = array("h", (round(sample * gain) for sample in samples))
        if sys.byteorder != "little":
            scaled.byteswap()
        adjusted[key] = scaled.tobytes()
        gains[key] = round(20 * log10(gain), 2)
    return adjusted, gains


def phrase_markers(rows):
    """Pick review anchors at audible corrections, preferring confirmed internal boundaries."""
    markers = {}
    for row in rows:
        for block in row.get("blocks", ()):
            pitch = block["pitch"]
            swing = max(block["gainsDb"]) - min(block["gainsDb"])
            pitch_change = pitch.get("beforeErrorSt", 0.) - pitch.get("afterErrorSt", 0.) if pitch["status"] == "applied" else 0.
            if swing < 1. and pitch_change < .4:
                continue
            score = swing + pitch_change + (4 if row["match"] == "matched-pauses" else 0)
            stamp = row["dubStartMs"] + block["dubOffsetMs"]
            markers[stamp] = score
    return sorted(sorted(markers, key=markers.get, reverse=True)[:12])


def equalizer_tracks(source, baseline, intervals, folder, *, broad_balance=False):
    """Prepare the EQ comparison and calibrate all four files by measured loudness."""
    aligned = folder / "source.wav"
    write_pcm(aligned, source)
    paths = {"original": aligned, "baseline": baseline, **render_eq(baseline, folder, broad_balance=broad_balance)}
    matched, gains = match_loudness(paths, folder)
    adjusted = {}
    for name, path in matched.items():
        pcm = read_pcm(path)
        if len(pcm) != len(source):
            raise ValueError("Equalization changed the comparison clock.")
        adjusted[name] = pcm
    return adjusted, gains, [start for start, _ in intervals]


def pause_bounds(path):
    """Measure candidate pauses on an isolated track and return milliseconds."""
    return [(round(row["start"] * 1000), round(row["end"] * 1000))
            for row in quiet_spans(path, min_duration_ms=80, include_edges=True)]


def source_cue_bounds(transcript, duration_ms):
    """Read original Studio transcript cues, including speech omitted from the dub."""
    data = json.loads(transcript.read_text(encoding="utf-8"))
    rows = data.get("segments") if isinstance(data, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError("The source transcript must contain timed segments on the video clock.")
    for row in rows:
        start, end = (row.get("startMs"), row.get("endMs")) if isinstance(row, dict) else (None, None)
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= duration_ms:
            raise ValueError("The source transcript must match the comparison duration and clock.")
    return [{"startMs": row["startMs"], "endMs": row["endMs"]} for row in rows]


def cut_comparison(tracks, source, baseline, report, requests, folder, *, source_transcript=None):
    """Cut every variant at identical speech-safe positions and mark clip starts."""
    aligned = folder / "aligned-source-for-cuts.wav"
    write_pcm(aligned, source)
    duration = report["durationMs"]
    cues = report["cues"]
    if source_transcript is not None:
        cues = [*cues, *source_cue_bounds(source_transcript, duration)]
    ranges = plan_excerpts(requests, cues, duration,
                           source_pauses=pause_bounds(aligned), dub_pauses=pause_bounds(baseline))
    slices = [slice(byte_index(start), byte_index(end)) for start, end in ranges]
    excerpts = {key: b"".join(pcm[part] for part in slices) for key, pcm in tracks.items()}
    markers, clock = [], 0
    for start, end in ranges:
        markers.append(clock)
        clock += end - start
    return excerpts, clock, markers, ranges


def build(args):
    """Write a complete pack atomically with shuffled letters and a separate audit."""
    baseline = read_pcm(args.baseline)
    report = json.loads(args.report.read_text(encoding="utf-8"))
    intervals = cue_intervals(report, len(baseline) // 2)
    source = aligned_source(read_pcm(args.source), len(baseline), args.source_offset_ms)
    if args.output.exists():
        raise ValueError("The output directory already exists.")
    with TemporaryDirectory(dir=args.output.parent, prefix=".dub-comparison-") as temporary:
        scratch = Path(temporary)
        tracks = {"original": source, "baseline": baseline}
        use_equalizer = args.mode in ("equalizer", "spectral-balance")
        if use_equalizer:
            tracks, gains, markers = equalizer_tracks(
                source, args.baseline, intervals, scratch, broad_balance=args.mode == "spectral-balance",
            )
            details = {"equalizerMarkers": markers}
        elif args.mode == "phrase-blocks":
            aligned = scratch / "source.wav"
            dynamics, delivered = scratch / "level.wav", scratch / "delivered.wav"
            write_pcm(aligned, source)
            rows = render_phrase_prosody(aligned, args.baseline, report["cues"], delivered, dynamics_output=dynamics)
            tracks.update(level=read_pcm(dynamics), expression=read_pcm(delivered))
            markers = phrase_markers(rows)
            details = {"phraseContours": rows}
        elif args.mode == "expressive":
            level, expression, cues = derive_expression_tracks(source, baseline, report["cues"], scratch)
            tracks.update(level=level, expression=expression)
            markers = sorted(row["startMs"] for row in cues if row["pitch"]["status"] == "applied")
            details = {"expressiveCues": cues}
        else:
            timing, grain, pauses, voiced = derive_tracks(source, baseline, intervals, scratch)
            tracks.update(timing=timing, grain=grain)
            markers = sorted({row["cueStartMs"] for row in pauses} | {row["startMs"] for row in voiced})
            details = {"pauseChanges": pauses, "roughnessWindows": voiced}
        if len({sha256(pcm).digest() for pcm in tracks.values()}) != len(tracks):
            raise ValueError("The source did not yield four distinct comparison tracks.")
        if use_equalizer:
            adjusted = tracks
        else:
            adjusted, gains = level_match(tracks, shared_synthesis_gain=args.mode != "acoustic")
        duration = report["durationMs"]
        if requests := getattr(args, "excerpt", None):
            adjusted, duration, markers, ranges = cut_comparison(
                adjusted, source, args.baseline, report, requests, scratch,
                source_transcript=getattr(args, "source_transcript", None),
            )
            details.update(requestedExcerptsMs=requests, actualExcerptsMs=ranges)
            if len({sha256(pcm).digest() for pcm in adjusted.values()}) != len(adjusted):
                raise ValueError("The selected audio did not yield four distinct comparison tracks.")
        versions = list(tracks)[1:]
        SystemRandom().shuffle(versions)
        labels = dict(zip(("a", "b", "c"), versions, strict=True))
        if len(markers) > 12:
            markers = [markers[index * (len(markers) - 1) // 11] for index in range(12)]
        output = scratch / "pack"
        output.mkdir(mode=0o700)
        write_pcm(output / "original.wav", adjusted["original"])
        for key, version in labels.items():
            write_pcm(output / f"{key}.wav", adjusted[version])
        manifest = {"version": 1, "id": uuid4().hex, "title": args.title, "durationMs": duration,
                    "markers": markers, "labels": labels}
        audit = {"baselinePcmSha256": sha256(baseline).hexdigest(), "cueCount": len(intervals),
                 "gainDb": gains, **details}
        for filename, data in (("manifest.json", manifest), ("audit.json", audit)):
            (output / filename).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        output.rename(args.output)
    return {key: len(rows) for key, rows in details.items()}


def main():
    """Build a pack from application-compatible mono 24 kHz WAVs and their cue report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="isolated original speech WAV")
    parser.add_argument("--baseline", type=Path, required=True, help="unmodified fitted dub WAV")
    parser.add_argument("--report", type=Path, required=True, help="dub report with duration and source cues")
    parser.add_argument("--title", required=True)
    parser.add_argument("--mode", choices=("acoustic", "expressive", "phrase-blocks", "equalizer", "spectral-balance"), default="acoustic")
    parser.add_argument("--source-offset-ms", type=int, default=0)
    parser.add_argument("--excerpt", action="append", nargs=2, type=int, metavar=("START_MS", "END_MS"),
                        help="extract a range, expanding its boundaries to keep whole phrases; repeat for a montage")
    parser.add_argument("--source-transcript", type=Path,
                        help="Studio analysis JSON on the same video clock, to protect lines skipped by the dub")
    parser.add_argument("--output", type=Path, required=True, help="new destination directory")
    args = parser.parse_args()
    if not 1 <= len(args.title) <= 160 or abs(args.source_offset_ms) > 900_000:
        parser.error("Title or source offset is out of range.")
    print(json.dumps(build(args)))


if __name__ == "__main__":
    main()
