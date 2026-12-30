"""Working-set estimates for native workers without a tensor layout or measured profile."""
from contextlib import nullcontext
import os
from pathlib import Path

from voice_studio.core import memory_budget
from voice_studio.core.host_limits import MIB

# Resident and cold launches of the same models must use the same estimate.
# Geometry, Sherpa and GigaAM match their existing ModelManager admission costs.
# Other entries are starting allowances for runtime + buffers, not measured RSS.
WHISPER_BASE_MIB = 768
_WORKER_MIB = {
    "speech.whisper_service": WHISPER_BASE_MIB,
    "speech.gigaam_worker": 640,
    "speech.speaker_review": 250,
    "speech.speaker_diarization": 900,
    "speech.diarization_resident": 900,
    "vision.geometry_track": 384,
    "vision.geometry_resident": 384,
    "vision.nano_service": 1024,
    "vision.video_scene": 1536,
    "vision.background_scene": 1536,
    "workers.light_asd_worker": 1536,
    "workers.asd_batch": 1024,
    "workers.mrx_audio_worker": 1536,
    "workers.dub_background_worker": 1536,
    "workers.person_layer_worker": 1536,
    "workers.face_motion_worker": 768,
}
# These launchers are charged by their parent before Popen using the selected
# checkpoint and runtime plan. No environment flag can suppress admission.
_PARENT_OWNED = {"workers.resident_tts", "workers.commercial_voice_worker", "workers.model_worker"}
_UTILITIES = {"vision.activity_startup", "workers.capture_isolation_worker"}


def embedding_mib():
    """Allow for both Sherpa and the opt-in ORT/Core ML session in each worker."""
    if os.getenv("AG_MEDIA_PILOT") == "1" and os.getenv("AG_MEDIA_ERES_COREML") == "1":
        return 640
    return _WORKER_MIB["speech.speaker_review"]


def worker_reservation(module):
    """Return the launch context for a Studio module, with or without its package prefix.

    Reserve before model imports, including cold retries. PP-OCR keeps this
    same lease through idle waits. Shared admission failures propagate.
    """
    name = module.removeprefix("voice_studio.")
    if name in _PARENT_OWNED or name in _UTILITIES:
        return nullcontext()
    if name == "vision.pp_ocr_worker":
        from voice_studio.core.pp_memory import reservation
        return reservation()
    if name == "speech.speaker_review":
        return memory_budget.reserve(embedding_mib())
    return memory_budget.reserve(_WORKER_MIB.get(name, 512))


def weight_mib(path):
    """Round a local checkpoint up once. Missing paths use the caller's model floor."""
    if not path:
        return 0
    try:
        return (Path(path).stat().st_size + MIB - 1) // MIB
    except FileNotFoundError:
        return 0


def whisper_mib(path):
    """Allow at least the Base estimate and additional space for large decoders."""
    return max(WHISPER_BASE_MIB, weight_mib(path) + 512)
