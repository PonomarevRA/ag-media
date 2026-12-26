"""Select complete OmniVoice takes before any background mix or prosody transfer."""

from dataclasses import dataclass
import json
import math
import re
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import wave

from voice_paths import model_path
from voice_studio.core.analysis_cancel import analysis_check_output
from voice_studio.core.optional_runtime import runtime_environment, sherpa_ready
from voice_studio.core.worker_process import worker_command
from voice_studio.mod_runtime import is_replacement, model_resource
from voice_studio.mods import ModError
from voice_studio.speech.gigaam import MODEL_FILES, SLOT, gigaam_ready
from voice_studio.speech import recognition
from voice_studio.synthesis.engines import bounded_timeout
from voice_studio.synthesis.clone_quality import intrusion_count
from voice_studio.synthesis.speech_metrics import ERES2NET, word_error_rate


@dataclass
class Take:
    """Pair the slot-fitted PCM with its unmodified prompt for later short lines."""
    fitted: tuple
    raw: bytes
    seed: int
    original_pace: bool
    prompt_text: str = ""


def available():
    """Avoid speculative inference when the local judges are absent."""
    try:
        weights = model_resource("speech.embedding-resource", "builtin.sherpa-embedding", ERES2NET)
        return sherpa_ready() and weights.is_file() and gigaam_ready()
    except (ModError, OSError, ValueError):
        return False


def measure(text, row):
    """Keep the text for comparison only and record bounded acoustic evidence."""
    errors = word_error_rate(text.replace("\u0301", ""), row["text"], language="ru")
    cosine, distance = row["cosine"], row["bandErrorDb"]
    if errors is None or not -1 <= cosine <= 1 or not math.isfinite(distance) or distance < 0:
        raise ValueError("Invalid take metrics")
    # At equal WER, two dB of spectral error cost 0.04 cosine.
    return dict(wordErrorRate=round(errors, 5), speakerCosine=round(cosine, 5),
                bandErrorDb=round(distance, 3), quality=round(cosine - .02 * min(distance, 12), 5))


def score(row):
    """Bound the weaker recognizer's influence on short names and accented speech."""
    return round(row["quality"] - .10 * min(1., row.get("whisperErrorRate", 0)), 5)


def choose(rows, text=""):
    """Word accuracy dominates timbre. Stable ties preserve the first complete take."""
    # One missed name can change half a short call. Speaker scores are noisy at this length.
    if 1 <= len(re.findall(r"\w+", text.replace("\u0301", ""))) <= 2:
        exact = [i for i, row in enumerate(rows)
                 if row["wordErrorRate"] == 0 and row.get("whisperErrorRate") == 0]
        if exact:
            return max(exact, key=lambda i: score(rows[i]))
    # At equal word accuracy prefer a take without evidence of prompt leakage.
    return min(range(len(rows)), key=lambda i: (rows[i]["wordErrorRate"],
                                                rows[i].get("referenceIntrusions") or 0, -score(rows[i])))


def crosscheck(folder, rows, text, deadline):
    """Run one context-free local Whisper batch for equally intelligible finalists."""
    best = min(row["wordErrorRate"] for row in rows)
    indices = [i for i, row in enumerate(rows) if row["wordErrorRate"] == best]
    if len(indices) < 2 or not recognition.ready():
        return False
    jobs = [(folder / f"{i}.wav", folder / f"words-{i}") for i in indices]
    try:
        if is_replacement("speech.asr", "builtin.whisper-base"):
            return False
        results = recognition.run_whisper(jobs, "ru", ["-mc", "0", "-nt"], recognition.MODEL,
                                          4, bounded_timeout(deadline, 45), 0)
        errors = []
        for result in results:
            heard = " ".join(segment["text"] for segment in result["transcription"])
            errors.append(word_error_rate(text.replace("\u0301", ""), heard, language="ru"))
        if len(errors) != len(indices) or None in errors:
            return False
    except (ModError, OSError, ValueError, LookupError, TypeError, subprocess.SubprocessError):
        return False
    for i, error in zip(indices, errors, strict=True):
        rows[i]["whisperErrorRate"] = round(error, 5)
    return True


def evaluate(folder, reference, window, takes, deadline):
    """Score only the current source interval and valid candidates in one local worker."""
    for index, take in enumerate(takes):
        (folder / f"{index}.pcm").write_bytes(take.fitted[0])
    weights = model_resource("speech.embedding-resource", "builtin.sherpa-embedding", ERES2NET)
    command = worker_command(sys.executable, "voice_studio.workers.dub_take_worker",
                             folder, reference, *window, len(takes), weights,
                             *[model_path("gigaam-v4", name) for name in MODEL_FILES])
    if not SLOT.acquire(blocking=False):
        raise ValueError("Local speech recognition busy")
    try:
        output = analysis_check_output(command, env=runtime_environment("gigaam", extra_groups=("sherpa",)),
                                       timeout=bounded_timeout(deadline, 45), stderr=subprocess.DEVNULL)
        return json.loads(output)
    finally:
        SLOT.release()


def select(takes, text, reference, window, deadline, report):
    """Return one intact take. An optional judge failure never discards a usable export."""
    report.update(selected=1, eligible=len(takes), status="single", needsReview=True)
    if len(takes) == 1:
        return takes[0]
    try:
        with TemporaryDirectory(dir=reference.parent) as tmp:
            evidence = evaluate(Path(tmp), reference, window, takes, deadline)
            rows = []
            for candidate, metrics in zip(takes, evidence, strict=True):
                count = intrusion_count(text, metrics["text"], [candidate.prompt_text], "ru")
                rows.append(dict(seed=candidate.seed, sourcePace=candidate.original_pace, referenceIntrusions=count,
                                 fallback=candidate.fitted[-1], **measure(text, metrics)))
            verified = crosscheck(Path(tmp), rows, text, deadline)
        for row in rows:
            row["score"] = score(row)
        best = choose(rows, text)
        report.update(status="ranked", selected=best + 1, candidates=rows,
                      judges=["gigaam-v4", "eres2net", "speech-bands-v1"])
        if verified:
            report["judges"].append("whisper")
        report["needsReview"] = bool(rows[best]["wordErrorRate"] or rows[best].get("whisperErrorRate")
                                     or rows[best]["referenceIntrusions"])
        return takes[best]
    except (ModError, OSError, ValueError, LookupError, TypeError, AttributeError, wave.Error, subprocess.SubprocessError) as error:
        report.update(status="unavailable", reason=type(error).__name__)
        return takes[0]
