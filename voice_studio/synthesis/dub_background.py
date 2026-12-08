"""Separate a continuous source bed and mix it with an aligned dub."""

from voice_studio.mod_runtime import model_provider

from array import array
import logging
import os
import re
import subprocess
import sys

from voice_studio.core.optional_runtime import runtime_environment, runtime_ready
from voice_studio.core.worker_process import worker_command
from voice_studio.synthesis.engines import ROOT, ffmpeg
from voice_studio.speech.media_transcript import FORMATS, audio_offset

MODEL_NAME = "hdemucs-high-musdb-plus"
BACKGROUND_WAV = "background.wav"
DUB_BED_WAV = "background-for-dub.wav"
RATE = 44_100
BEFORE_CUE_MS = 220
AFTER_CUE_MS = 300
MERGE_GAP_MS = 330
FADE_MS = 83
SPEECH_BEFORE_MS = 115
SPEECH_AFTER_MS = 145
SPEECH_MERGE_GAP_MS = 90
MIN_REFERENCE_PAUSE_MS = 700
PAUSE_GUARD_MS = 150
MIN_RESTORED_PAUSE_MS = 220
from voice_paths import model_path

MODEL = model_path("separation", "hdemucs_high_trained.pt")
PYTHON = ROOT / ".engines" / "coqui" / "bin" / "python"


def managed_separator_ready():
    """Check the verified TorchAudio runtime and the shared CPU Torch dependency."""
    return runtime_ready("dub-background") and runtime_ready("light-asd")


def separator_ready():
    """Recognize both the native installation and the existing source environment."""
    return MODEL.is_file() and (managed_separator_ready() or PYTHON.is_file())


def timeline_end(duration_ms):
    """Return an audio filter that yields exactly the requested length at RATE."""
    return f"apad,atrim=end_sample={duration_ms * RATE // 1000}"


@model_provider('audio.background', 'builtin.hdemucs')
def prepare_background(source, duration_ms, folder):
    """Extract stereo ambience at source timestamps using an offline model worker."""
    if not separator_ready():
        raise ValueError("Установи «Фон для дубляжа (HDemucs)» в настройках моделей.")
    managed = managed_separator_ready()
    interpreter = sys.executable if managed else PYTHON
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    if managed:
        env = runtime_environment("dub-background", env, extra_groups=("light-asd",))
    original = folder / "background-input.wav"
    output = folder / BACKGROUND_WAV
    offset = audio_offset(source)
    timing = f"asetpts=PTS-STARTPTS,aresample={RATE}:async=1:first_pts=0,adelay={offset}:all=1"
    ffmpeg(["-protocol_whitelist", "file,pipe", "-format_whitelist", FORMATS, "-i", str(source), "-map", "0:a:0",
            "-ac", "2", "-af", f"{timing},{timeline_end(duration_ms)}", "-c:a", "pcm_f32le", str(original)])
    timeout = max(90, min(1200, 60 + duration_ms // 1000))
    try:
        command = worker_command(interpreter, "voice_studio.workers.dub_background_worker", original, MODEL, output)
        subprocess.run(command, check=True, capture_output=True, timeout=timeout, env=env)
    except (OSError, subprocess.SubprocessError) as error:
        details = getattr(error, "stderr", None) or str(error)
        logging.getLogger(__name__).warning("HDemucs separation failed: %s", details[-1200:])
        raise ValueError("HDemucs не смог выделить музыку и фон из исходной дорожки.") from error
    return output


def recover_dialogue_reference(folder, output, sample_rate):
    """Subtract the aligned HDemucs bed to estimate the source speech without another model run."""
    original = folder / "background-input.wav"
    bed = folder / BACKGROUND_WAV
    ffmpeg(["-i", str(original), "-i", str(bed), "-filter_complex",
            "[0:a][1:a]amix=inputs=2:weights='1 -1':duration=first:normalize=0",
            "-ac", "1", "-ar", str(sample_rate), "-c:a", "pcm_s16le", str(output)])


def _replacement_windows(cues, duration_ms, before, after, merge_gap):
    """Return merged bed windows with the specified millisecond guards around every cue."""
    windows = []
    for cue in cues:
        start, end = cue["startMs"], cue["endMs"]
        start = min(start, cue.get("sourceSpeechStartMs", start), cue.get("renderedStartMs", start))
        end = max(end, cue.get("sourceSpeechEndMs", end), cue.get("renderedEndMs", end))
        windows.append((max(0, start - before), min(duration_ms, end + after)))
    merged = []
    for start, end in sorted(windows):
        if merged and start - merged[-1][1] <= merge_gap:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _reference_pauses(path):
    """Measure near-silent intervals in the original-minus-bed speech estimate."""
    minimum = MIN_REFERENCE_PAUSE_MS / 1000
    # Keep the entire crossfade inside the quiet interval after the safety guard.
    guard = PAUSE_GUARD_MS + FADE_MS
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-v", "info", "-i", str(path),
         "-af", f"silencedetect=noise=-48dB:d={minimum}", "-f", "null", "-"],
        capture_output=True, check=True, text=True, timeout=45,
    )
    pauses = []
    start = None
    for boundary, seconds in re.findall(r"silence_(start|end): (-?[0-9]+(?:\.[0-9]+)?)", result.stderr):
        ms = round(float(seconds) * 1000)
        if boundary == "start":
            start = ms + guard
        elif start is not None:
            end = ms - guard
            if end - start >= MIN_RESTORED_PAUSE_MS:
                pauses.append((start, end))
            start = None
    return pauses


def _restore_pauses(windows, pauses):
    """Cut confidently quiet pockets out of replacement windows while keeping speech guards."""
    remaining, restored = [], 0
    for start, end in windows:
        position = start
        for quiet_start, quiet_end in pauses:
            if quiet_end <= position:
                continue
            if quiet_start >= end:
                break
            left, right = max(position, quiet_start), min(end, quiet_end)
            if right - left < MIN_RESTORED_PAUSE_MS or (left == start and right == end):
                continue
            if left > position:
                remaining.append((position, left))
            position = right
            restored += 1
        if position < end:
            remaining.append((position, end))
    return remaining, restored


def _fade_samples(length, reverse=False):
    """Encode a portable float32 weight ramp with exact endpoints."""
    positions = range(length - 1, -1, -1) if reverse else range(length)
    ramp = array("f", (position / max(1, length - 1) for position in positions))
    if sys.byteorder != "little":
        ramp.byteswap()
    return ramp.tobytes()


def _write_bed_weights(path, windows, duration_ms):
    """Write mono float32 weights at the mix sample rate using sparse zero runs."""
    total = duration_ms * RATE // 1000
    chunk = array("f", [1.0]) * RATE
    if sys.byteorder != "little":
        chunk.byteswap()
    full = chunk.tobytes()
    stem_frames = transition_frames = 0
    fade = FADE_MS * RATE // 1000
    with path.open("wb") as output:
        for start_ms, end_ms in windows:
            start, end = start_ms * RATE // 1000, end_ms * RATE // 1000
            width = min(fade, (end - start) // 2)
            attack = width if start else 0
            release = width if end != total else 0
            output.seek(start * 4)
            output.write(_fade_samples(attack))
            count = end - start - attack - release
            blocks, tail = divmod(count, RATE)
            for _ in range(blocks):
                output.write(full)
            output.write(full[:tail * 4])
            output.write(_fade_samples(release, reverse=True))
            stem_frames += count
            transition_frames += attack + release
        output.truncate(total * 4)
    return {"sourceFrames": total - stem_frames - transition_frames,
            "separatedFrames": stem_frames, "transitionFrames": transition_frames}


def prepare_dub_bed(folder, cues, duration_ms, *, mode="cue-windows"):
    """Render a stereo dub bed with complementary source and separator gain on the video clock."""
    if mode not in ("cue-windows", "speech-windows"):
        raise ValueError("Неизвестный режим сохранения фона дубляжа.")
    original = folder / "background-input.wav"
    separated = folder / BACKGROUND_WAV
    if not original.is_file():
        return separated, {"mode": "separated", "file": separated.name, "outsideDialogue": "separated"}
    windows = _replacement_windows(cues, duration_ms, BEFORE_CUE_MS, AFTER_CUE_MS, MERGE_GAP_MS)
    reopened = 0
    if mode == "speech-windows":
        try:
            pauses = _reference_pauses(folder / "reference-dialogue.wav")
            narrow = _replacement_windows(cues, duration_ms, SPEECH_BEFORE_MS, SPEECH_AFTER_MS, SPEECH_MERGE_GAP_MS)
            windows, reopened = _restore_pauses(narrow, pauses)
        except (OSError, subprocess.SubprocessError) as error:
            logging.getLogger(__name__).warning("Adaptive dub bed uses cue windows: %s", error)
            mode = "cue-windows"
    if not windows:
        return original, {"mode": mode, "file": original.name, "outsideDialogue": "original",
                          "sourceFrames": duration_ms * RATE // 1000, "separatedFrames": 0,
                          "transitionFrames": 0, "reopenedPauses": reopened}
    output = folder / DUB_BED_WAV
    weights = folder / "dub-bed-weights.f32"
    try:
        counts = _write_bed_weights(weights, windows, duration_ms)
        filters = ("[2:a]pan=stereo|c0=c0|c1=c0,asplit=2[bedgain][inverted];"
                   "[inverted]aeval=1-val(0)|1-val(1):c=stereo[sourcegain];"
                   "[0:a][sourcegain]amultiply[orig];[1:a][bedgain]amultiply[bed];"
                   f"[orig][bed]amix=inputs=2:duration=first:normalize=0,{timeline_end(duration_ms)}")
        ffmpeg(["-i", str(original), "-i", str(separated), "-f", "f32le", "-ar", str(RATE),
                "-ac", "1", "-i", str(weights), "-filter_complex", filters, "-c:a", "pcm_f32le", str(output)])
    finally:
        weights.unlink(missing_ok=True)
    return output, {"mode": mode, "file": output.name, "outsideDialogue": "original",
                    "reopenedPauses": reopened, **counts}


def mix_english(dialogue, background, duration_ms, output):
    """Center the dub on a continuous stereo bed without gating or clock shifts."""
    # The limiter's latency compensation keeps both tracks on the source clock.
    filters = (f"[0:a]aresample={RATE},pan=stereo|c0=0.707*c0|c1=0.707*c0[voice];"
               "[voice][1:a]amix=inputs=2:duration=longest:normalize=0,"
               f"alimiter=limit=0.94:attack=5:release=70:level=0:latency=1,{timeline_end(duration_ms)}")
    ffmpeg(["-i", str(dialogue), "-i", str(background), "-filter_complex", filters,
            "-c:a", "pcm_s24le", str(output)])
