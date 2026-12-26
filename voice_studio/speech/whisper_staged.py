"""Strict opt-in for the private single-processor GGML weight loader."""
import os
from pathlib import Path

from voice_studio import inference_pilot
from voice_studio.speech.whisper_assets import BASE_BYTES, BASE_SHA256


# A checkpoint's name alone is not evidence of its GGML layout or quantization.
CHECKPOINTS = {
    "ggml-base.bin": (BASE_BYTES, BASE_SHA256),
    "ggml-base-q5_1.bin": (59_707_625, "422f1ae452ade6f30a004d7e5c6a43195e4433bc370bf23fac9cc591f01a8898"),
    "ggml-small-q5_1.bin": (190_085_487, "ae85e4a935d7a567bd102fe55afc16bb595bdb618e11b2fc7591bc08120411bb"),
    "ggml-large-v3-turbo-q5_0.bin": (574_041_195, "394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2"),
}


def requested():
    """An explicit staging request must never be downgraded to an eager worker."""
    return os.getenv("AG_MEDIA_WHISPER_STAGED") == "1"


def unavailable(reason):
    """Explain a rejected request without disclosing any paths, audio or transcript."""
    inference_pilot.event("whisper_staged_unavailable", reason=reason)
    return ValueError(f"Поэтапная загрузка Whisper недоступна. {reason} Полная модель не запускалась.")


def binary(model):
    """Require the private executable and the exact verified file before opening a worker."""
    if not inference_pilot.enabled() or os.getenv("VOICE_WHISPER_CLI"):
        raise unavailable("Включите AG_MEDIA_PILOT=1 и уберите переопределение VOICE_WHISPER_CLI.")
    name = "staged-whisper-cli.exe" if os.name == "nt" else "staged-whisper-cli"
    helper = inference_pilot.accelerator_dir() / name
    if not helper.is_file() or helper.is_symlink() or not os.access(helper, os.X_OK):
        raise unavailable("Соберите staged-whisper-cli через scripts/build_whisper_staged.py.")
    model = Path(model)
    expected = CHECKPOINTS.get(model.name)
    if not expected or not model.is_file() or model.is_symlink():
        raise unavailable("Нужен проверенный файл Base, Base Q5_1, Small Q5_1 или Large v3 Turbo Q5_0.")
    try:
        if model.stat().st_size != expected[0] or inference_pilot.digest(model) != expected[1]:
            raise unavailable("Размер или контрольная сумма модели не совпадает с проверенной версией.")
    except OSError as error:
        raise unavailable("Не удалось прочитать файл модели.") from error
    return helper
