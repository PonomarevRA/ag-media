"""Transcribe a local recording with multilingual Whisper."""

from voice_studio import inference_pilot
from voice_studio.core import memory_budget
from voice_studio.core.inference_memory import whisper_mib
from voice_studio.model_manager import MANAGER
from voice_studio.core.analysis_cancel import acquire_for_analysis, check_cancelled, kill_worker, run_analysis_process
from voice_studio.core.media_resources import (
    WhisperThreads, host_memory_mib, host_threads, pilot_resources, resource_override, whisper_threads,
)
from voice_studio.mod_runtime import current_snapshot, model_provider

import json
import os
import re
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Lock
from time import monotonic

from voice_paths import model_path, temporary_directory
from voice_studio.synthesis.engines import bounded_timeout, normalize
from voice_studio.speech import whisper_staged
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
                   model=None, threads=None, translate=False):
    """Return timed segments on mono 16 kHz PCM. Omit threads to allow calibrated selection."""
    return recognize_result(wav, output, language, words, timeout, wait, timestamps,
                            model=model, threads=threads, translate=translate)["transcription"]


def recognize_result(wav, output, language, words=False, timeout=90, wait=30, timestamps=True, *,
                     model=None, threads=None, translate=False):
    """Read timed text and detected language together, preserving an explicit thread ceiling."""
    options = ["-sow", "-ml", "1"] if words else ([] if timestamps else ["-nt"])
    if translate:
        options.append("-tr")
    return run_whisper([(wav, output)], language, options, model, threads, timeout, wait)[0]


def _confident_language(log, language):
    """Require a matching CLI score before overriding a requested clip language."""
    if not isinstance(language, str) or language not in CLIP_LANGUAGES:
        return False
    pattern = rb"^whisper_full_with_state: auto-detected language: ([a-z]+) \(p = ([01]\.\d+)\)\r?$"
    matches = re.findall(pattern, log, re.MULTILINE)
    if len(matches) != 1:
        return False
    code, score = matches[0]
    return code.decode("ascii") == language and 0.95 <= float(score) <= 1.0


def _record_whisper_threads(stage, policy, threads):
    """Record the CPU limits and final width without audio paths or transcript data."""
    if inference_pilot.enabled():
        inference_pilot.event("whisper_threads", stage=stage, requested=policy.requested,
                              configured=policy.configured, capacity=policy.capacity, threads=threads)


def detect_whisper_language(wav, output, model=None, threads=4, *, require_confidence=False):
    """
    Identify the language in the first 30 seconds under the captured provider's CPU limit.

    Args:
        wav: Mono input clip or an isolated probe from one end of a clip.
        output: Output prefix for the temporary language report.
        model: Whisper checkpoint, defaulting to Base.
        threads: Caller ceiling for this probe.
        require_confidence: Require a matching high-confidence diagnostic from the CLI.

    Returns:
        The detected language, or None if the probe is unavailable or inconclusive.

    Raises:
        ValueError: An explicit caller limit is not a positive integer.
        ModError: The selected speech provider is unavailable.
    """
    # Probes call the CLI directly, so they must read the same snapshot as model_provider.
    settings = current_snapshot().selected_settings("speech.asr", default=whisper_mod_for_model(model))
    policy = whisper_threads(threads, settings.get("threads"))
    threads = policy.count
    model = MODEL if model is None else model
    if not ready(model) or not acquire_for_analysis(LOCK, 15):
        return None
    prefix = output.with_name(output.name + "-language")
    try:
        binary = whisper_staged.binary(model) if whisper_staged.requested() else current_cli()
        command = [str(binary), "-m", str(model), "-f", str(wav), "-l", "auto", "-dl",
                   "-d", "30000", "-ng", "-t", str(threads), "-oj", "-of", str(prefix)]
        with memory_budget.reserve(whisper_mib(model)):
            _record_whisper_threads("language", policy, threads)
            run = run_analysis_process(command, check=True, timeout=30, stdout=subprocess.DEVNULL,
                                       stderr=subprocess.PIPE if require_confidence else subprocess.DEVNULL)
        result = read_whisper_output(prefix).get("result")
        language = result.get("language") if isinstance(result, dict) else None
        if not isinstance(language, str):
            return None
        if require_confidence and not _confident_language(run.stderr, language):
            return None
        return language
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
    if os.getenv("AG_MEDIA_SUSTAINED") == "1":
        from voice_studio.load_monitor import capacity
        if capacity(2) == 1:
            return 1
    if len(jobs) < 2 or os.getenv("VOICE_ASR_PARALLEL", "1") == "0":
        return 1
    budget = pilot_resources()
    cores = budget.threads if budget else resource_override("VOICE_CPU_BUDGET", host_threads())
    memory = budget.memory_mib if budget else host_memory_mib()
    # The first preview and the language retry often contain only two windows.
    # Keep extra headroom for concurrent scene analysis while they run.
    if len(jobs) < 4:
        return 2 if cores >= 2 * threads + 6 and memory >= 24576 else 1
    return 2 if cores >= 2 * threads + 4 and memory >= 16384 else 1


def _reserve_decoders(model, recovery):
    """Try two complete decoder sets for recovery or keep just one, never a partial second."""
    cost = whisper_mib(model)
    if recovery:
        try:
            return memory_budget.reserve(2 * cost), True
        except memory_budget.MemoryBudgetError as error:
            if error.available_mib is None or error.available_mib < cost:
                raise
    return memory_budget.reserve(cost), False


def whisper_command(base, jobs):
    """Pair each excerpt with its own output prefix in CLI order."""
    command = list(base)
    for wav, output in jobs:
        command.extend(["-f", str(wav), "-of", str(output)])
    return command


class RecoveryPreview:
    """
    Carry the first two validated reports through an ordinary progress callback.

    The caller creates one instance per independent Turbo batch. Completion count
    alone cannot identify the preview when a later window finishes first.
    """

    def __init__(self, progress, publish):
        """
        Forward counts to progress and let publish validate the first pair once.
        """
        self.progress = progress
        self.publish = publish

    def __call__(self, completed):
        """
        Pass the number of readable reports to the existing progress sink.
        """
        self.progress(completed)


def watch_whisper_windows(command, jobs, timeout, on_window, *, second=None):
    """
    Collect independent CLI results in jobs order under the caller's lock.

    The optional second command shares the same timeout in seconds. A combined
    preview batch renews its budget once where the original second batch began.
    Unfinished rows stay None and cancellation always reaps both processes.
    """
    results = [None] * len(jobs)
    completed = 0
    deadline = monotonic() + timeout
    preview = on_window if isinstance(on_window, RecoveryPreview) else None

    def collect():
        """
        Retry incomplete JSON and emit the preview as soon as both indices exist.
        """
        nonlocal completed, deadline, preview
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
            if preview is not None and None not in results[:2]:
                preview.publish(results[:2])
                preview = None
                deadline = monotonic() + timeout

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
    if preview is not None:
        # A failed lane can still leave one usable preview excerpt.
        preview.publish(results[:2])
    return results


def whisper_checkpoint(mod_id):
    """
    Return the configured CLI checkpoint for a builtin Whisper provider.

    Args:
        mod_id: Full provider ID verified by the captured mod registry.

    Returns:
        The path used both for recovery decisions and explicit CLI overrides.

    Raises:
        KeyError: The builtin has no Whisper checkpoint mapping.
    """
    return {
        "builtin.whisper-base": MODEL,
        "builtin.whisper-small": SMALL_MODEL,
        "builtin.whisper-recovery": RECOVERY_MODEL,
        "builtin.whisper-live": MODEL.with_name("ggml-base-q5_1.bin"),
    }[mod_id]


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


def _reuse_candidate(language, model, options):
    """Allow first-window reuse only for a local Studio build and the tested Base weights."""
    if language != "auto" or model != MODEL or options not in ([], ["-sow", "-ml", "1"]):
        return None
    if not inference_pilot.enabled() or os.getenv("AG_WHISPER_REUSE", "1") != "1":
        return None
    return _pilot_cpu_binary("reuse-whisper-cli", model)


def _recovery_reuse_candidate(model, options, threads):
    """
    Select the pinned CPU helper for a single automatic-language Turbo retry.

    The bundled helper reuses the language probe's first encoder output in the
    same file. Return None for any unqualified model, options or thread count.
    """
    if not inference_pilot.enabled() or os.getenv("AG_MEDIA_RECOVERY_REUSE") != "1":
        return None
    if os.getenv("AG_WHISPER_REUSE", "1") != "1" or threads != 4:
        return None
    if os.getenv("VOICE_WHISPER_CLI") or os.getenv("VOICE_WHISPER_RECOVERY_MODEL"):
        return None
    if model != RECOVERY_MODEL or model.name != "ggml-large-v3-turbo-q5_0.bin":
        return None
    if options != ["-mc", "0", "-bs", "1", "-bo", "1", "-nf"]:
        return None
    helper = inference_pilot.accelerator_dir() / "reuse-whisper-cli"
    expected_size, expected_digest = whisper_staged.CHECKPOINTS[model.name]
    try:
        if helper.is_symlink() or not helper.is_file() or not os.access(helper, os.X_OK):
            return None
        if inference_pilot.digest(helper) != "d1378f22c635853cbed2a0dbe1499de514922b84e50d76f7afae7e724bcaa2d3":
            return None
        if inference_pilot.digest(current_cli()) != "9f0512e700391da6766c7e7bd9fac75ca197ac183f2032e036f98035cc246ebb":
            return None
        if model.is_symlink() or model.stat().st_size != expected_size:
            return None
        if inference_pilot.digest(model) == expected_digest:
            return helper
    except OSError:
        return None
    return None


def _known_candidate(language, model, options, threads):
    """Allow opt-in sampler changes only for the tested four-thread Base word mode."""
    if not inference_pilot.enabled() or os.getenv("AG_WHISPER_KNOWN") != "1":
        return None
    if language not in ("hi", "ru") or threads != 4 or model != MODEL:
        return None
    if options != ["-sow", "-ml", "1"]:
        return None
    return _pilot_cpu_binary("known-whisper-cli", model)


def _pilot_cpu_binary(name, model):
    """Use a fixed local executable with pinned Base weights and no custom CLI."""
    if os.getenv("VOICE_WHISPER_CLI"):
        return None
    from voice_studio.speech.whisper_assets import BASE_SHA256
    if os.name == "nt":
        name += ".exe"
    binary = inference_pilot.accelerator_dir() / name
    try:
        if binary.is_file() and not binary.is_symlink() and os.access(binary, os.X_OK):
            if inference_pilot.digest(model) == BASE_SHA256:
                return binary
    except OSError:
        pass
    return None


def _metal_candidate(jobs, language, options, model, threads, on_window):
    """Return a verified CLI for one profiled Russian transcript or None for the normal CPU path."""
    if on_window is not None or len(jobs) != 1 or not inference_pilot.enabled():
        return None
    if language != "ru" or threads != 4 or options not in ([], ["-sow", "-ml", "1"]):
        return None
    if model not in (MODEL, SMALL_MODEL, RECOVERY_MODEL):
        return None
    return inference_pilot.whisper_binary(model)


def _validate_timed_rows(rows):
    """Reject malformed text or millisecond ranges before publishing a timed transcript."""
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("text"), str):
            raise ValueError("invalid transcription row")
        offsets = row.get("offsets")
        if not isinstance(offsets, dict):
            raise ValueError("missing transcription offsets")
        start, end = offsets.get("from"), offsets.get("to")
        if type(start) is not int or type(end) is not int or not 0 <= start <= end:
            raise ValueError("invalid transcription offsets")


def _whisper_attempt(command, job, deadline, *, require_language=False, expected_language=None):
    """Publish one timed result before the monotonic deadline after optional language checks.

    Auto mode needs a nonempty language. A forced language must match exactly
    when expected_language is supplied. An invalid trial stays in its temporary directory.
    """
    wav, output = job
    # A failed CLI can leave valid-looking JSON. Isolate each attempt until the result is validated.
    with TemporaryDirectory(dir=output.parent, prefix=".whisper-") as work:
        prefix = Path(work) / "result"
        check_cancelled()
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(command, 0)
        run_analysis_process(whisper_command(command, [(wav, prefix)]), check=True, timeout=remaining,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        result = read_whisper_output(prefix)
        _validate_timed_rows(result["transcription"])
        if require_language or expected_language is not None:
            # Require the detected language for auto, or the exact requested one for known-language mode.
            details = result.get("result")
            language = details.get("language") if isinstance(details, dict) else None
            if not isinstance(language, str) or not language.strip():
                raise ValueError("Whisper did not return a detected language")
            if expected_language is not None and language != expected_language:
                raise ValueError("Whisper returned a different language")
        check_cancelled()
        prefix.with_suffix(".json").replace(output.with_suffix(".json"))
        return [result]


def _run_qualified_whisper(binary, args, cpu_command, job, model, deadline):
    """Return timed segments from the qualified CLI, retrying once on CPU within the original deadline."""
    inference_pilot.event("whisper_selected", backend="metal", model=model.name)
    try:
        return _whisper_attempt([str(binary), *args], job, deadline)
    except (BrokenPipeError, ConnectionResetError, subprocess.TimeoutExpired):
        raise
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        check_cancelled()
        if monotonic() >= deadline:
            raise
        inference_pilot.event("whisper_fallback", backend="cpu", model=model.name, reason=type(exc).__name__)
    inference_pilot.event("whisper_selected", backend="cpu", model=model.name)
    return _whisper_attempt(cpu_command, job, deadline)


def _hindi_threads(jobs, language, options, model, threads, on_window, timeout):
    """Tune only the offline Hindi Base word pass, preserving live and translation budgets."""
    if (language != "hi" or timeout != 600 or threads != 4 or model != MODEL
            or on_window is not None or len(jobs) != 1 or not inference_pilot.enabled()):
        return None
    from voice_studio import flow_whisper
    if options != flow_whisper.WORD_MODE:
        return None
    budget = MANAGER.plan()
    plan = flow_whisper.candidate(model, current_cli(), budget)
    if plan:
        from voice_studio.vision.early_activity import CURRENT
        # A standalone calibration has no simultaneous face detectors or diarization.
        # Keep the original decoder if its measured alternative would oversubscribe.
        active = CURRENT.get()
        if active:
            from voice_studio.flow_schedule import whisper_capacity

            free = whisper_capacity(budget.threads, active)
            if plan[1] > free:
                shared = flow_whisper.candidate(model, current_cli(), budget, max_threads=free)
                inference_pilot.event("flow_schedule", stage="whisper", threads=shared[1] if shared else 4,
                                      available=free, reason="shared-video" if active.get("speech_width") else "face-reserve")
                return shared[1] if shared else None
        return plan[1]
    return None


def _hindi_attempt(args, count, command, job, deadline):
    """Retry the original four-thread command after a recoverable local decoder failure."""
    inference_pilot.event("whisper_selected", backend="cpu", model=MODEL.name, threads=count, language="hi")
    try:
        tuned = [str(current_cli()), *args, "-ng", "-t", str(count)]
        return _whisper_attempt(tuned, job, deadline)
    except (BrokenPipeError, ConnectionResetError, subprocess.TimeoutExpired):
        raise
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        check_cancelled()
        if monotonic() >= deadline:
            raise
        inference_pilot.event("whisper_fallback", backend="cpu", model=MODEL.name, threads=4,
                              language="hi", reason=type(error).__name__)
        return _whisper_attempt(command, job, deadline)


def _try_cpu_candidate(binary, backend, command, job, model, language, deadline):
    """Validate an alternate CLI before publication and retry stock within the same deadline."""
    expected = None if language == "auto" else language
    try:
        result = _whisper_attempt([str(binary), *command[1:]], job, deadline,
                                  require_language=True, expected_language=expected)
        inference_pilot.event("whisper_selected", backend=backend, model=model.name)
        return result
    except (BrokenPipeError, ConnectionResetError, subprocess.TimeoutExpired):
        raise
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        check_cancelled()
        inference_pilot.event("whisper_fallback", backend=backend, reason=type(error).__name__)
        return _whisper_attempt(command, job, deadline)


def _resident_whisper(jobs, language, options, model, threads, timeout, wait, on_window, device, deadline,
                      *, scheduled=False):
    """Keep the admission decision for scheduled clips and tune legacy requests as before."""
    from voice_studio.speech.whisper_client import attempt, eligible
    if not eligible(jobs, language, options, model, threads, timeout, on_window):
        return None
    if (_known_candidate(language, model, options, threads)
            or _metal_candidate(jobs, language, options, model, threads, on_window)):
        return None
    tuned = threads
    if not scheduled:
        tuned = _hindi_threads(jobs, language, options, model, threads, on_window, timeout) or threads
    if device == "cpu":
        return attempt(jobs[0], model, language, options, tuned, device, deadline, wait)
    if device != "metal" or not MANAGER.plan().gpu or not MANAGER.gpu_slot.acquire(blocking=False):
        return None
    try:
        return attempt(jobs[0], model, language, options, tuned, device, deadline, wait)
    finally:
        MANAGER.gpu_slot.release()


def _staged_whisper(jobs, language, options, model, threads, timeout, wait, on_window):
    """Serialize a validated CPU run. An eager retry would defeat the requested memory policy."""
    if len(jobs) != 1 or on_window is not None or timeout is None:
        raise whisper_staged.unavailable("Поддерживается один файл с заданным временем ожидания.")
    if options not in ([], ["-nt"], ["-sow", "-ml", "1"]):
        raise whisper_staged.unavailable("Поддерживается только распознавание речи без перевода.")
    if not acquire_for_analysis(LOCK, wait):
        raise ValueError("Whisper уже обрабатывает запись. Попробуй ещё раз.")
    try:
        deadline = monotonic() + timeout
        check_cancelled()
        binary = whisper_staged.binary(model)
        command = [str(binary), "-m", str(model), "-l", language, "-oj", *options, "-ng", "-t", str(threads)]
        expected = None if language == "auto" else language
        try:
            with memory_budget.reserve(whisper_mib(model)):
                result = _whisper_attempt(command, jobs[0], deadline, require_language=True, expected_language=expected)
        except memory_budget.MemoryBudgetError:
            raise
        except (BrokenPipeError, ConnectionResetError):
            raise
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            check_cancelled()
            raise whisper_staged.unavailable("Не удалось получить корректный ответ за отведённое время.") from error
        inference_pilot.event("whisper_selected", backend="cpu-staged", model=model.name)
        return result
    finally:
        LOCK.release()


def _hardware_route(jobs, language, options, model, threads, timeout, on_window):
    """Return a binding schedule only for the calibrated offline CPU contract."""
    if "AG_MEDIA_WHISPER_BATCH" in os.environ:
        return None
    if (timeout != 600 or language != "hi" or model != MODEL or threads != 4
            or options != ["-sow", "-ml", "1"] or len(jobs) != 1 or on_window is not None):
        return None
    if (os.getenv("AG_MEDIA_WHISPER_DEVICE", "cpu") != "cpu" or os.getenv("VOICE_WHISPER_MODEL")
            or os.getenv("VOICE_WHISPER_CLI") or os.getenv("VOICE_RESOURCE_PROFILE")
            or os.getenv("AG_WHISPER_KNOWN") == "1" or os.getenv("VOICE_ASR_PARALLEL") == "0"):
        return None
    from voice_studio.hardware_schedule import current
    return current("whisper")


@model_provider('speech.asr', whisper_mod)
def run_whisper(jobs, language, options, model, threads, timeout, wait, *, on_window=None):
    """
    Select a native decoder and preserve its thread budget through all attempts.

    Args:
        jobs: Ordered input WAV paths and output prefixes.
        language: Whisper language code or auto.
        options: Decoder flags shared by this batch.
        model: Checkpoint path or None for Base.
        threads: Explicit width, None for calibration or the provider's captured limits.
        timeout: Batch timeout in seconds, if bounded.
        wait: Maximum lock wait in seconds.
        on_window: Optional callback for completed independent recovery windows.

    Returns:
        Ordered decoder reports, possibly incomplete for windowed recovery.

    Raises:
        ValueError: The model is unavailable, the lock times out or decoding fails.
    """
    policy = threads if isinstance(threads, WhisperThreads) else whisper_threads(threads)
    threads = policy.count
    model = MODEL if model is None else model
    staged = whisper_staged.requested()
    if not staged and not ready(model):
        raise ValueError("Локальная модель Whisper недоступна.")
    schedule = None
    if not staged and policy.automatic:
        schedule = _hardware_route(jobs, language, options, model, threads, timeout, on_window)
    if schedule is not None:
        threads = min(schedule.threads, policy.capacity)
    _record_whisper_threads("decode", policy, threads)
    if staged:
        return _staged_whisper(jobs, language, options, model, threads, timeout, wait, on_window)
    shadow = None
    deadline = None
    batch = os.getenv("AG_MEDIA_WHISPER_BATCH") == "1"
    if schedule is not None:
        batch = schedule.whisper and threads == schedule.threads
    # A four-thread caller limit must never be mistaken for the tunable default.
    fixed = schedule is not None or not policy.automatic
    if batch and timeout == 600:
        deadline = monotonic() + timeout
        try:
            device = os.getenv("AG_MEDIA_WHISPER_DEVICE", "cpu")
            shadow = _resident_whisper(jobs, language, options, model, threads, timeout, wait,
                                       on_window, device, deadline, scheduled=fixed)
        except subprocess.TimeoutExpired as error:
            raise ValueError("Whisper не смог расшифровать запись.") from error
        if shadow is not None and device == "cpu":
            inference_pilot.event("whisper_selected", backend="cpu-resident", model=model.name)
            return [shadow]
    results = _stock_whisper(jobs, language, options, model, threads, timeout, wait, on_window, deadline,
                             scheduled=fixed)
    if shadow is not None:
        # Metal changes some timestamps and words. Keep this an observation-only lane.
        equal = all(shadow.get(k) == results[0].get(k) for k in ("result", "transcription"))
        observed, expected = shadow["transcription"], results[0]["transcription"]
        same_text = same_offsets = 0
        for actual, reference in zip(observed, expected):
            same_text += actual.get("text") == reference.get("text")
            same_offsets += actual.get("offsets") == reference.get("offsets")
        inference_pilot.event("whisper_batch_shadow", match=equal, published="stock",
                              language=language, stock_rows=len(expected), metal_rows=len(observed),
                              same_text=same_text, same_offsets=same_offsets)
    return results


def _probe_small(command, job, model, language, deadline):
    """Measure one opt-in encoder while retaining the ordinary CPU decoder lease."""
    from voice_studio.speech import encoder_probe
    probe = encoder_probe.candidate(model)
    if probe is None:
        return None
    try:
        # Core ML buffers are additional to the already reserved CPU decoder.
        extra = memory_budget.reserve(512)
    except memory_budget.MemoryBudgetError:
        inference_pilot.event("encoder_probe_skip", reason="memory")
        return None
    with extra:
        return _try_cpu_candidate(probe, "coreml-probe", command, job, model, language, deadline)


def _stock_whisper(jobs, language, options, model, threads, timeout, wait, on_window, deadline, *, scheduled=False):
    """Preserve the original deadline and any scheduled CPU width on direct and fallback CLI calls."""
    if deadline is not None:
        remaining = max(0, deadline - monotonic())
        wait = min(wait, remaining) if wait is not None else remaining
    if not acquire_for_analysis(LOCK, wait):
        raise ValueError("Whisper уже обрабатывает запись. Попробуй ещё раз.")
    lease = None
    try:
        recovery = on_window is not None and options[:2] == ["-mc", "0"] and recovery_workers(jobs, threads) == 2
        lease, parallel = _reserve_decoders(model, recovery)
        if on_window is not None:
            inference_pilot.event("whisper_windows", windows=len(jobs), lanes=2 if parallel else 1,
                                  threads=threads)
        args = ["-m", str(model), "-l", language, "-oj", *options]
        parallelism = ["-t", str(threads)]
        command = [str(current_cli()), *args, "-ng", *parallelism]
        budget = timeout
        started = monotonic()
        if deadline is not None:
            timeout = deadline - started
            if timeout <= 0:
                raise subprocess.TimeoutExpired(command, 0)
        if on_window is not None and len(jobs) == 1 and language == "auto" and budget == 40:
            candidate = _recovery_reuse_candidate(model, options, threads)
            if candidate is not None:
                rows = _try_cpu_candidate(candidate, "cpu-recovery-reuse", command, jobs[0],
                                          model, language, started + timeout)
                on_window(1)
                return rows
        if len(jobs) == 1 and on_window is None and timeout is not None:
            if model == SMALL_MODEL and os.getenv("AG_MEDIA_ENCODER_PROBE") == "1":
                rows = _probe_small(command, jobs[0], model, language, started + timeout)
                if rows is not None:
                    return rows
            if language == "auto":
                candidate = _reuse_candidate(language, model, options)
                backend = "cpu-window-reuse"
            else:
                candidate = _known_candidate(language, model, options, threads)
                backend = "cpu-known-sampler"
            if candidate is not None:
                return _try_cpu_candidate(candidate, backend, command, jobs[0], model, language, started + timeout)
        if not scheduled:
            tuned = _hindi_threads(jobs, language, options, model, threads, on_window, budget)
            if tuned is not None:
                return _hindi_attempt(args, tuned, command, jobs[0], started + timeout)
        binary = _metal_candidate(jobs, language, options, model, threads, on_window) if timeout is not None else None
        if binary is not None and MANAGER.plan().gpu and MANAGER.gpu_slot.acquire(blocking=False):
            try:
                return _run_qualified_whisper(binary, [*args, *parallelism], command, jobs[0], model, started + timeout)
            finally:
                MANAGER.gpu_slot.release()
        inference_pilot.event("whisper_selected", backend="cpu", model=model.name, threads=threads)
        # Only context-free recovery windows may be split. Regular clips share
        # decoder history, so they must remain in the original process.
        if parallel:
            left, right = jobs[::2], jobs[1::2]
            if isinstance(on_window, RecoveryPreview):
                # Cross the tails so an expensive preview and a long remaining
                # lane need not share one decoder. The collector keeps source order.
                left[0], right[0] = right[0], left[0]
            return watch_whisper_windows(whisper_command(command, left), jobs, timeout, on_window,
                                         second=whisper_command(command, right))
        command = whisper_command(command, jobs)
        if on_window is not None:
            return watch_whisper_windows(command, jobs, timeout, on_window)
        run_analysis_process(command, check=True, timeout=timeout, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return [read_whisper_output(output) for _, output in jobs]
    except (BrokenPipeError, ConnectionResetError, memory_budget.MemoryBudgetError):
        raise
    except (OSError, KeyError, ValueError, subprocess.SubprocessError) as exc:
        raise ValueError("Whisper не смог расшифровать запись. Текст можно ввести вручную.") from exc
    finally:
        if lease is not None:
            lease.release()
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
