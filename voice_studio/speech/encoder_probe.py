"""Opt-in Core ML measurement for the Small encoder in an isolated Studio build."""
import os
import sys

from voice_studio import inference_pilot
from voice_studio.speech import whisper_staged


def requested():
    """Require an explicit experiment with a bundled helper, never a profile-supplied command."""
    return (inference_pilot.enabled() and sys.platform == "darwin"
            and os.getenv("AG_MEDIA_ENCODER_PROBE") == "1"
            and os.getenv("AG_MEDIA_PILOT_DEVICE", "auto") == "auto"
            and not os.getenv("VOICE_WHISPER_CLI")
            and "AG_WHISPER_COREML_CPU" not in os.environ
            and (inference_pilot.accelerator_dir() / "whisper-ane").is_file())


def candidate(model):
    """Pin the test helper and GGML input. Compiled encoders live beside the isolated input."""
    if model.name != "ggml-small-q5_1.bin" or not requested():
        return None
    binary = inference_pilot.accelerator_dir() / "whisper-ane"
    package = model.with_name("ggml-small-encoder.mlmodelc")
    try:
        if binary.is_symlink() or not os.access(binary, os.X_OK) or not package.is_dir():
            return None
        if inference_pilot.digest(binary) != "8690b633cfa49519fe053730783c7e13b7649733726807042d02200ca1e8c979":
            return None
        size, digest = whisper_staged.CHECKPOINTS[model.name]
        if model.stat().st_size == size and inference_pilot.digest(model) == digest:
            return binary
    except OSError:
        return None
    return None
