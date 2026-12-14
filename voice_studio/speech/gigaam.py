"""Run the optional Russian ASR provider outside the Studio process."""

import json
import os
import subprocess
import sys
from threading import Lock

from voice_paths import model_path
from voice_studio.model_manager import MANAGER
from voice_studio.core.analysis_cancel import acquire_for_analysis, analysis_check_output
from voice_studio.core.optional_runtime import runtime_environment, runtime_ready
from voice_studio.core.worker_process import worker_command
from voice_studio.speech.gigaam_resident import RESIDENT


GIGAAM_ID = "builtin.gigaam-v4"
GIGAAM_CAPABILITY = "speech.asr.ru"
GIGAAM_MODEL = "gigaam-v4-rnnt-int8"
MODEL_FILES = ("v4_rnnt_encoder.int8.onnx", "v4_rnnt_advance.onnx", "v4_rnnt_e2e_vocab.txt")
SLOT = Lock()


def close_worker():
    """Release the optional resident process without resetting lifetime counters."""
    RESIDENT.close()


def worker_stats():
    """Report resident activity without exposing transcripts or filenames."""
    return RESIDENT.stats()


def gigaam_ready():
    """Check the optional runtime and model files without loading weights."""
    from voice_studio.provision.assets import GIGAAM
    return runtime_ready("gigaam") and all(asset.present() for asset in GIGAAM)


def russian_provider(snapshot):
    """Resolve the enabled Russian provider while preserving an explicit third-party ASR override."""
    from voice_studio.mods import ModError

    override = snapshot.to_wire()["selections"].get("speech.asr")
    if override and not override.startswith("builtin.whisper-"):
        return None
    try:
        provider = snapshot.selected(GIGAAM_CAPABILITY)
    except ModError:
        return None
    if provider == GIGAAM_ID and not gigaam_ready():
        return None
    return provider


def run_gigaam(payload):
    """Decode one canonical PCM recording, returning Whisper-compatible timed rows."""
    from voice_studio import inference_pilot

    job, = payload["jobs"]
    wav, _ = job
    options = payload.get("options", [])
    threads = payload.get("threads")
    if not acquire_for_analysis(SLOT, 20):
        raise ValueError("GigaAM занята другим заданием.")
    try:
        paths = [model_path("gigaam-v4", name) for name in MODEL_FILES]
        words = "-sow" in options
        if inference_pilot.enabled() and os.getenv("VOICE_GIGAAM_MODE", "resident") == "resident":
            threads = min(MANAGER.plan().threads, inference_pilot.threads(threads or 4))
            with MANAGER.lease("gigaam", 640, close_worker) as resident:
                if resident:
                    return [RESIDENT.run(wav, paths, words, threads, inference_pilot.idle_seconds(), timeout=240)]
        close_worker()
        command = worker_command(sys.executable, "voice_studio.speech.gigaam_worker", wav,
                                 *paths, int(words), threads or 4)
        body = analysis_check_output(command, env=runtime_environment("gigaam"),
                                       stderr=subprocess.DEVNULL, timeout=240)
        return [json.loads(body)]
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        raise ValueError("GigaAM не смогла обработать запись.") from error
    finally:
        SLOT.release()
