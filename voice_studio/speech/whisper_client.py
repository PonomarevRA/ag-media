"""Opt-in, deadline-aware Whisper service for independent, timed Base clips."""
from concurrent.futures import ThreadPoolExecutor, wait
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore
from time import monotonic
import wave

from voice_studio import inference_pilot, service_pool
from voice_studio.core.analysis_cancel import acquire_for_analysis, check_cancelled
from voice_studio.core.worker_process import worker_command
from voice_studio.speech.transcription_languages import CLIP_LANGUAGES
from voice_studio.speech.whisper_assets import BASE_SHA256, whisper_base_model
from voice_studio.speech.whisper_service import LIBRARY, encode

SLOTS = BoundedSemaphore(4)
IO = ThreadPoolExecutor(max_workers=4, thread_name_prefix="whisper-client")


def eligible(jobs, language, options, model, threads, timeout, on_window):
    """Preserve alternate CLIs, translation, live capture, window jobs and auto detection."""
    return (service_pool.enabled("whisper") and timeout == 600 and on_window is None
            and len(jobs) == 1 and language in CLIP_LANGUAGES and 1 <= threads <= 32
            and not os.getenv("VOICE_WHISPER_CLI") and not os.getenv("VOICE_WHISPER_MODEL")
            and model == whisper_base_model() and options in ([], ["-sow", "-ml", "1"])
            and LIBRARY.is_file() and not LIBRARY.is_symlink())


def exchange(directory, model, device, packet, deadline):
    """Run socket operations outside the analysis thread to preserve cancellation polling."""
    from ag_container.resident import connect_or_start
    if inference_pilot.digest(model) != BASE_SHA256:
        raise ValueError("Unqualified model")
    command = worker_command(sys.executable, "voice_studio.speech.whisper_service", directory, device)
    client = connect_or_start(directory, command, timeout=max(.01, deadline-monotonic()))
    try:
        return client.request(packet, timeout=max(.01, deadline-monotonic()))
    finally:
        client.close()


def request(job, model, language, options, threads, device, deadline):
    """Remove the native cancellation lease even if the caller abandons the socket."""
    directory = service_pool.directory("whisper", f"v1-{BASE_SHA256}-{device}")
    token = secrets.token_bytes(16)
    packet = encode(job[0], language, bool(options), threads, token)
    lease = directory / token.hex()
    lease.touch(mode=0o600, exist_ok=False)
    try:
        check_cancelled()
        future = IO.submit(exchange, directory, model, device, packet, deadline)
        while True:
            check_cancelled()
            remaining = deadline-monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired("whisper-batch", 0)
            if wait((future,), timeout=min(.1, remaining)).done:
                break
        metadata, data = future.result().split(b"\n", 1)
        return json.loads(metadata), json.loads(data.decode(errors="replace"))
    finally:
        lease.unlink(missing_ok=True)


def attempt(job, model, language, options, threads, device, deadline, wait_seconds):
    """Publish only a fully validated result, otherwise leave the stock caller untouched."""
    from voice_studio.speech.recognition import _validate_timed_rows
    start = monotonic()
    remaining = max(0, deadline - monotonic())
    allowance = min(wait_seconds, remaining) if wait_seconds is not None else remaining
    if not acquire_for_analysis(SLOTS, allowance):
        raise ValueError("Whisper queue full")
    try:
        metadata, result = request(job, model, language, options, threads, device, deadline)
        rows = result.get("transcription")
        if not isinstance(rows, list) or not rows or result["result"]["language"] != language:
            raise ValueError("Invalid language or rows")
        _validate_timed_rows(rows)
        for key in ("pid", "call", "group", "decode_ms"):
            if type(metadata[key]) is not int or metadata[key] < 0:
                raise ValueError("Invalid decoder metadata")
        if (metadata["device"], metadata["language"], metadata["threads"], metadata["words"]) != (
                device, language, threads, bool(options)):
            raise ValueError("Whisper service profile mismatch")
        check_cancelled()
        if device == "cpu":
            output = Path(job[1]).with_suffix(".json")
            with TemporaryDirectory(dir=output.parent, prefix=".whisper-service-") as work:
                tmp = Path(work) / "result.json"
                tmp.write_text(json.dumps(result), encoding="utf-8")
                check_cancelled()
                tmp.replace(output)
        inference_pilot.event("whisper_batch", request_ms=round(1000*(monotonic()-start)),
                              device=device, pid=metadata["pid"], call=metadata["call"],
                              group=metadata["group"], tensor_batch=1, language=language,
                              threads=threads, words=bool(options), decode_ms=metadata["decode_ms"])
        return result
    except (OSError, ValueError, ImportError, KeyError, TypeError, AttributeError, EOFError, wave.Error) as exc:
        check_cancelled()
        inference_pilot.event("whisper_batch_fallback", reason=type(exc).__name__)
        return None
    finally:
        SLOTS.release()
