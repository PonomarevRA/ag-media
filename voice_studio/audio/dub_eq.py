"""Classical voice EQ and loudness matching for a controlled listening comparison."""

import json
from math import isfinite
import subprocess

from voice_studio.synthesis.engines import ffmpeg

# A broad low shelf and a small boost in the articulation band.
STATIC_EQ = "highpass=f=62,bass=f=185:g=-3,equalizer=f=1650:t=o:w=1.6:g=1.1"
# Attack and release keep the low-mid cut from jumping between waveform peaks.
DYNAMIC_EQ = (
    "highpass=f=62,"
    "adynamicequalizer=dfrequency=145:dqfactor=.8:tfrequency=148:tqfactor=.85:"
    "threshold=.029:attack=28:release=190:mode=cutabove:auto=disabled:ratio=4:range=5,"
    "equalizer=f=1650:t=o:w=1.6:g=1.1"
)


# Leave the fundamental below the target region and restore the articulation band.
SPECTRAL_BALANCE = (
    "highpass=f=62,equalizer=f=330:t=q:w=.8:g=-6.5,"
    "equalizer=f=2100:t=o:w=2:g=4.5,treble=f=3500:g=2"
)
ADAPTIVE_RESONANCE = (
    "highpass=f=62,equalizer=f=330:t=q:w=.95:g=-3.5,"
    "adynamicequalizer=dfrequency=340:dqfactor=.75:tfrequency=335:tqfactor=.85:"
    "threshold=.017:attack=22:release=130:mode=cutabove:auto=disabled:ratio=5:range=7,"
    "equalizer=f=2100:t=o:w=2:g=4.5,treble=f=3500:g=2"
)

def render_eq(source, folder, *, broad_balance=False):
    """Render a fixed and a dynamic alternative in either target frequency region."""
    if broad_balance:
        presets = (("spectral-balance", SPECTRAL_BALANCE), ("adaptive-resonance", ADAPTIVE_RESONANCE))
    else:
        presets = (("static-eq", STATIC_EQ), ("dynamic-eq", DYNAMIC_EQ))
    outputs = {}
    for name, chain in presets:
        target = folder / f"{name}.wav"
        # Keep headroom for intermediate PCM16 before matching the playback gains.
        ffmpeg(["-i", str(source), "-af", f"volume={-8 if broad_balance else -3}dB,{chain}", "-c:a", "pcm_s16le", str(target)])
        outputs[name] = target
    return outputs


def measure_loudness(path):
    """Read EBU integrated loudness and true peak in LUFS and dBTP."""
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-i", str(path), "-af", "loudnorm=print_format=json",
         "-f", "null", "-"], capture_output=True, check=True, text=True, timeout=60,
    )
    start = result.stderr.rindex("{")
    stats = json.loads(result.stderr[start:result.stderr.index("}", start) + 1])
    loudness, peak = float(stats["input_i"]), float(stats["input_tp"])
    if not isfinite(loudness) or not isfinite(peak) or loudness <= -65:
        raise ValueError("The comparison track has no measurable dialogue.")
    return loudness, peak


def match_loudness(tracks, folder):
    """Apply constant gains to a common LUFS target with at least 1.5 dB of true-peak headroom."""
    stats = {name: measure_loudness(path) for name, path in tracks.items()}
    target = min(-20., *(loudness - peak - 1.5 for loudness, peak in stats.values()))
    outputs, gains = {}, {}
    for name, path in tracks.items():
        loudness, _ = stats[name]
        gain = target - loudness
        output = folder / f"matched-{name}.wav"
        ffmpeg(["-i", str(path), "-af", f"volume={gain:.5f}dB", "-c:a", "pcm_s16le", str(output)])
        outputs[name] = output
        gains[name] = round(gain, 2)
    return outputs, gains
