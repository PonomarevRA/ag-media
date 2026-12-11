"""Transcribe a local recording with multilingual Whisper."""

from voice_studio.core.analysis_cancel import acquire_for_analysis, check_cancelled, kill_worker, run_analysis_process
from voice_studio.core.media_resources import host_memory_mib, host_threads, pilot_resources
from voice_studio.mod_runtime import current_snapshot, model_provider

import json
import os
from pathlib import Path
import subprocess
from threading import Lock
from time import monotonic

from voice_paths import model_path, temporary_directory
from voice_studio.synthesis.engines import bounded_timeout, normalize
from voice_studio.speech.whisper_assets import whisper_base_model, whisper_cli
from voice_studio.speech.transcription_languages import CLIP_LANGUAGES, STUDIO_LANGUAGES
from voice_studio.audio.pauses import annotate, quiet_spans

CLI = whisper_cli()
MODEL = whisper_base_model()
SMALL_MODEL = Path(os.getenv("VOICE_WHISPER_SMALL_MODEL", model_path("whisper", "ggml-small-q5_1.bin")))
RECOVERY_MODEL = Path(os.getenv("VOICE_WHISPER_RECOVERY_MODEL", model_path("whisper", "ggml-large-v3-turbo-q5_0.bin")))
LOCK = Lock()
TRANSLATION_BATCH_SIZE = 16


def current_cli():
    """Find a CLI added after the Studio started, preserving the original selection."""
    return CLI if CLI.is_file() else whisper_cli()


def ready(model=MODEL):
    """Report whether the local executable and model are present."""
    cli = current_cli()
    return cli.is_file() and os.access(cli, os.X_OK) and model.is_file()


def transcribe(root, language, audio, *, deadline=None):
    """Return a draft transcript without saving the input in the corpus."""
    return recognize(root, language, audio, deadline=deadline)["text"]


def recognize_file(wav, output, language, words=False, timeout=90, wait=30, timestamps=True, *,
                   model=None, threads=4, translate=False):
    """Run Whisper on prepared mono 16 kHz PCM and return timed segments."""
    return recognize_result(wav, output, language, words, timeout, wait, timestamps,
                            model=model, threads=threads, translate=translate)["transcription"]


def recognize_result(wav, output, language, words=False, timeout=90, wait=30, timestamps=True, *,
                     model=None, threads=4, translate=False):
    """Read Whisper's timed transcript and native language result from the same pass."""
    options = ["-sow", "-ml", "1"] if words else ([] if timestamps else ["-nt"])
    if translate:
        options.append("-tr")
    return run_whisper([(wav, output)], language, options, model, threads, timeout, wait)[0]


def detect_whisper_language(wav, output, model=None, threads=4):
    """Identify the language from Whisper's first 30 seconds without decoding text."""
    model = MODEL if model is None else model
    if not ready(model) or not LOCK.acquire(timeout=15):
        return None
    prefix = output.with_name(output.name + "-language")
    command = [str(current_cli()), "-m", str(model), "-f", str(wav), "-l", "auto", "-dl",
               "-d", "30000", "-ng", "-t", str(threads), "-oj", "-of", str(prefix)]
    try:
        subprocess.run(command, check=True, timeout=30, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return (read_whisper_output(prefix).get("result") or {}).get("language")
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    finally:
        LOCK.release()


def translate_clips(paths, language):
    """Translate independent short files, loading Whisper Small once per bounded batch."""
    # Batching shares the decoder's random state, which can change draft wording.
    chunk_size = TRANSLATION_BATCH_SIZE if os.getenv("VOICE_DUB_BATCH", "0") == "1" else 1
    translations = []
    for start in range(0, len(paths), chunk_size):
        batch = paths[start:start + chunk_size]
        jobs = [(wav, wav.with_suffix("")) for wav in batch]
        results = run_whisper(jobs, language, ["-nt", "-tr"], SMALL_MODEL, 4, 240, 30)
        translations.extend(" ".join(row["text"] for row in result["transcription"]) for result in results)
    return translations


def read_whisper_output(output):
    """Keep readable cues even when the CLI truncates a multibyte token."""
    result = json.loads(output.with_suffix(".json").read_text(encoding="utf-8", errors="replace"))
    if not isinstance(result, dict) or not isinstance(result.get("transcription"), list):
        raise ValueError("missing transcription")
    return result


def recovery_workers(jobs, threads):
    """Keep both independent decoders within the local offline CPU and memory budget."""
    if len(jobs) < 4 or os.getenv("VOICE_ASR_PARALLEL", "1") == "0":
        return 1
    budget = pilot_resources()
    cores = budget.threads if budget else host_threads()
    memory = budget.memory_mib if budget else host_memory_mib()
    return 2 if cores >= 2 * threads + 4 and memory >= 16384 else 1


def whisper_command(base, jobs):
    """Pair each excerpt with its own output prefix in CLI order."""
    command = list(base)
    for wav, output in jobs:
        command.extend(["-f", str(wav), "-of", str(output)])
    return command


def watch_whisper_windows(command, jobs, timeout, on_window, *, second=None):
    """Collect independent CLI results in input order under a single deadline and lock."""
    results = [None] * len(jobs)
    completed = 0
    deadline = monotonic() + timeout

    def collect():
        """A file still being written is retried until it parses."""
        nonlocal completed
        before = completed
        for index, (_, output) in enumerate(jobs):
            if results[index] is not None:
                continue
            try:
                results[index] = read_whisper_output(output)
            except (OSError, ValueError):
                continue
            completed += 1
        if completed != before:
            on_window(completed)

    children = []
    try:
        for batch in (command, second):
            if batch is not None:
                check_cancelled()
                children.append(subprocess.Popen(batch, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        while True:
            check_cancelled()
            active = next((child for child in children if child.poll() is None), None)
            remaining = deadline - monotonic()
            if active is None or remaining <= 0:
                break
            try:
                active.wait(timeout=min(.5, remaining))
            except subprocess.TimeoutExpired:
                pass
            collect()
    finally:
        for child in children:
            kill_worker(child, isolated=False)
    collect()
    return results


def whisper_mod_for_model(model):
    """Resolve the default provider for the same checkpoint used by the decoder."""
    if model is not None and Path(model).name == 'ggml-base-q5_1.bin':
        return 'builtin.whisper-live'
    if model is not None and Path(model) == SMALL_MODEL:
        return 'builtin.whisper-small'
    if model is not None and Path(model) == RECOVERY_MODEL:
        return 'builtin.whisper-recovery'
    return 'builtin.whisper-base'


def whisper_mod(jobs, language, options, model, *args, **kwargs):
    """Choose the native provider from Whisper's batch call."""
    return whisper_mod_for_model(model)


def resolve_whisper_language(requested, model, *, clip_languages=False):
    """Honor an explicit override, including auto, before consulting captured model settings."""
    if requested is not None:
        return requested
    supported = CLIP_LANGUAGES if clip_languages else STUDIO_LANGUAGES
    settings = current_snapshot().selected_settings("speech.asr", default=whisper_mod_for_model(model))
    language = settings.get("language")
    # A file-only language setting does not change the RU/EN policy for live capture.
    return language if isinstance(language, str) and language in supported else "auto"


@model_provider('speech.asr', whisper_mod)
def run_whisper(jobs, language, options, model, threads, timeout, wait, *, on_window=None):
    """Own the ASR slot for the entire batch, including any independent retry windows."""
    model = MODEL if model is None else model
    if not ready(model):
        raise ValueError("Локальная модель Whisper недоступна.")
    if not acquire_for_analysis(LOCK, wait):
        raise ValueError("Whisper уже обрабатывает запись. Попробуй ещё раз.")
    try:
        command = [str(current_cli()), "-m", str(model), "-l", language, "-oj", *options, "-ng", "-t", str(threads)]
        # Only context-free recovery windows may be split. Regular clips share
        # decoder history, so they must remain in the original process.
        if on_window is not None and options[:2] == ["-mc", "0"] and recovery_workers(jobs, threads) == 2:
            return watch_whisper_windows(whisper_command(command, jobs[::2]), jobs, timeout, on_window,
                                         second=whisper_command(command, jobs[1::2]))
        command = whisper_command(command, jobs)
        if on_window is not None:
            return watch_whisper_windows(command, jobs, timeout, on_window)
        run_analysis_process(command, check=True, timeout=timeout, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return [read_whisper_output(output) for _, output in jobs]
    except (BrokenPipeError, ConnectionResetError):
        raise
    except (OSError, KeyError, ValueError, subprocess.SubprocessError) as exc:
        raise ValueError("Whisper не смог расшифровать запись. Текст можно ввести вручную.") from exc
    finally:
        LOCK.release()


def recognize(root, language, audio, words=False, *, deadline=None, word_pause_min_ms=None):
    """Return timed words, optionally with silence measured on the same PCM wave."""
    with temporary_directory() as folder:
        work = Path(folder)
        source, wav = work / "input", work / "input.wav"
        source.write_bytes(audio)
        normalize(source, wav, duration_limit=90 if words else 45, sample_rate=16000, deadline=deadline)
        segments = recognize_file(wav, work / "transcript", language, words=words, wait=30 if words else 0,
                                  timestamps=words, timeout=bounded_timeout(deadline, 90))
        if words:
            if word_pause_min_ms is not None:
                return segments, quiet_spans(wav, word_pause_min_ms)
            return segments
        result = annotate(segments, quiet_spans(wav))
    if not result["text"]:
        raise ValueError("Разборчивой речи не найдено. Текст можно ввести вручную.")
    return result
