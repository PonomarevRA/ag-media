"""Local model comparisons with frozen settings and a common input and scoring rule."""

from collections import Counter
import json
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from voice_studio.core.optional_runtime import runtime_environment
from voice_studio.core.worker_process import worker_command
from voice_studio.mod_runtime import builtin_provider, execution_scope, worker_environment
from voice_studio.synthesis.engines import normalize
from voice_studio.synthesis.speech_metrics import speaker_cosine, speaker_encoder, word_error_rate
from .errors import ModError
from .schema import identifier

VISION = {"vision.ocr", "vision.objects", "vision.depth"}
RENDER = {"synthesis.tts", "audio.denoise"}


def _trials(snapshot, capability, candidates, language):
    """Validate all identities and settings before starting the first expensive operation."""
    if not isinstance(candidates, list) or not 2 <= len(candidates) <= 6:
        raise ModError("Choose 2–6 candidates")
    seen = set()
    trials = []
    for candidate in candidates:
        if not isinstance(candidate, dict) or set(candidate) - {"id", "modelId", "capability"}:
            raise ModError("Expected a candidate with id and optional modelId or capability")
        provider = identifier(candidate.get("id"), "provider")
        task = candidate.get("capability", capability)
        if task != capability and not (capability == "speech.asr" and task == "speech.asr.ru" and language == "ru"):
            raise ModError("Candidate task does not match the benchmark")
        trial = snapshot.for_candidate(task, provider, candidate.get("modelId"))
        variant = trial.selected_model(task)
        key = (task, provider, variant)
        if key in seen:
            raise ModError("Duplicate candidate")
        seen.add(key)
        trials.append((trial, {"id": provider, "capability": task, "modelId": variant,
                               "fingerprint": trial.fingerprint([task])}))
    return trials


def _transcription(path, work, language):
    """Use the same selected recognizer for all speech intelligibility checks."""
    from voice_studio.speech.recognition import recognize_file
    segments = recognize_file(path, work / "asr", language)
    return " ".join(segment["text"] for segment in segments)


def _vision(path, capability, reference):
    """Measure end-to-end cold worker cost, including image decoding and model load."""
    command = worker_command(sys.executable, "voice_studio.workers.model_benchmark_vision", path, capability)
    extra = ()
    if capability == "vision.depth":
        from voice_studio.vision.depth_anything import RUNTIME
        command.append(reference)
        extra = (RUNTIME,)
    env = runtime_environment("vision", worker_environment(), extra_groups=extra)
    result = subprocess.check_output(command, timeout=180, env=env, stderr=subprocess.DEVNULL)
    return json.loads(result)


def _infer(trial, task, provider, source, work, language, script, reference_text):
    """Run only the candidate stage. Output scoring and normalization are timed separately."""
    if task in VISION:
        return _vision(source, task, script)
    if task == "speech.asr":
        return _transcription(source, work, language)
    if task == "speech.asr.ru":
        from voice_studio.mod_contract_bridge import validate_provider_output
        payload = {"jobs": [[str(source), str(work / "asr")]], "language": "ru", "options": [], "threads": 4}
        result = trial.invoke(task, payload)
        validate_provider_output(task, payload, result)
        if len(result) != 1:
            raise ModError("Expected one transcription")
        return " ".join(row["text"] for row in result[0]["transcription"])
    output = work / "output.wav"
    if task == "audio.denoise":
        from voice_studio.audio.audio_processing import denoise_wave
        denoise_wave(source, output)
    else:
        from voice_studio.synthesis.engines import generate, native_tts_readiness
        slot = "qwen"
        if builtin_provider(trial, task, provider):
            slot = provider.removeprefix("builtin.")
            ready, reason = native_tts_readiness(slot, language)
            if not ready:
                raise ModError(reason)
        job = {"references": [{"path": str(source), "text": reference_text}], "seed": 42,
               "language": language, "text": script, "output": str(output)}
        generate(slot, job, False)
    return output


def _score(task, output, reference, language, work):
    """Return a loss to minimize. Object counts ignore order and do not measure localization."""
    if task == "vision.depth":
        return output, None
    if task == "vision.objects":
        labels = [] if reference == "[]" else reference.split(",")
        expected = Counter(label.strip().casefold() for label in labels if label.strip())
        actual = Counter(label.casefold() for label in output)
        matches = sum((expected & actual).values())
        total = sum(expected.values()) + sum(actual.values())
        return (1 - 2 * matches / total if total else 0), None
    seconds = None
    if task in RENDER:
        wav = work / "judge.wav"
        seconds = normalize(output, wav, duration_limit=60, sample_rate=16000)
        output = _transcription(wav, work, language)
    if len(output) > 8192:
        raise ModError("Transcript too long for a short benchmark")
    return word_error_rate(reference, output, language=language), seconds


def _measure(trial, row, source, seconds, reference, language, reference_text, repeats, root, include_transcript):
    """Keep individual timings and aggregate loss without ranking partial or failed runs."""
    timings, scores, factors = [], [], []
    similarities = []
    task = row["capability"]
    for _ in range(repeats):
        with TemporaryDirectory(dir=root) as folder:
            work = Path(folder)
            with execution_scope(trial):
                start = perf_counter()
                output = _infer(trial, task, row["id"], source, work, language, reference, reference_text)
                elapsed = perf_counter() - start
                timings.append(round(elapsed * 1000, 3))
                score, rendered = _score(task, output, reference, language, work)
                if include_transcript and repeats == 1 and task in {"speech.asr", "speech.asr.ru"}:
                    row["transcript"] = output
                if task == "synthesis.tts":
                    # The optional speaker encoder must not affect synthesis timing or WER.
                    try:
                        similarities.append(speaker_cosine(source, work / "judge.wav"))
                    except (ValueError, ModError):
                        pass
            scores.append(score)
            duration = rendered if task == "synthesis.tts" else seconds
            if duration:
                factors.append(elapsed / duration)
    row.update(status="ok", timesMs=timings, medianMs=median(timings), loss=round(median(scores), 6))
    if factors:
        row["realTimeFactor"] = round(median(factors), 5)
    if task == "synthesis.tts":
        row["speakerCosine"] = round(median(similarities), 5) if len(similarities) == repeats else None
        row["speakerEncoder"] = speaker_encoder() if row["speakerCosine"] is not None else None


def _validated_reference(capability, reference, language):
    """Keep control inputs local and distinguish an empty object list from missing text."""
    if not re.fullmatch("[a-z]{2,3}", language):
        raise ModError("Provide a language code")
    if capability == "vision.depth":
        path = Path(reference).expanduser()
        if not path.is_absolute() or path.suffix.lower() != ".png" or not path.is_file():
            raise ModError("Expected an absolute path to a reference depth PNG")
        return str(path)
    if capability == "vision.objects" and reference == "[]":
        return reference
    if not 1 <= len(reference) <= 500 or not re.search(r"\w", reference):
        raise ModError("Provide 1–500 characters of reference text")
    return reference


def compare_models(registry, capability, candidates, source, reference, *, language="en",
                   reference_text=None, repeats=1, include_transcript=False):
    """Run bounded sequential trials. Select the lowest median loss, breaking ties by speed."""
    if capability not in VISION | RENDER | {"speech.asr"} or type(repeats) is not int or not 1 <= repeats <= 3:
        raise ModError("Unsupported task or repeat count")
    reference = _validated_reference(capability, reference, language)
    if capability == "synthesis.tts" and (not reference_text or not reference_text.strip() or len(reference_text) > 500):
        raise ModError("TTS needs the transcript of the reference voice")
    path = Path(source).expanduser()
    if not path.is_absolute() or not path.is_file() or not 0 < path.stat().st_size <= 64 * 1024**2:
        raise ModError("Expected a local input up to 64 MiB")
    base = registry.snapshot()
    trials = _trials(base, capability, candidates, language)
    metrics = {"vision.objects": "1-labelCountF1", "vision.depth": "relativeDepthMAE"}
    report = {"metric": metrics.get(capability, "wordErrorRate"),
              "language": language, "results": [], "winner": None}
    if capability in RENDER:
        report["judge"] = base.selected("speech.asr", default="builtin.whisper-base")
        report["judgeFingerprint"] = base.fingerprint(["speech.asr"])
    with TemporaryDirectory() as folder:
        root = Path(folder)
        seconds = None
        if capability not in VISION:
            path = root / "input.wav"
            rate = 24000 if capability == "synthesis.tts" else 16000
            seconds = normalize(Path(source).expanduser(), path, duration_limit=30, sample_rate=rate)
        for trial, row in trials:
            try:
                _measure(trial, row, path, seconds, reference, language, reference_text, repeats, root, include_transcript)
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, KeyError, ImportError) as error:
                row.update(status="failed", error=type(error).__name__)
            report["results"].append(row)
    passed = [item for item in report["results"] if item["status"] == "ok"]
    if len(passed) >= 2:
        winner = min(passed, key=lambda item: (item["loss"], item["medianMs"]))
        report["winner"] = {key: winner[key] for key in ("id", "modelId", "capability")}
    return report
