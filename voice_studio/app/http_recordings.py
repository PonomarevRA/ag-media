"""Handle studio recordings, recognition trials and audio processing."""

from pathlib import Path
import re
from urllib.parse import unquote

from voice_paths import temporary_directory
from voice_studio.app.studio import require_text
from voice_studio.audio.audio_processing import process_wave
from voice_studio.speech.asr_context_graph import VERSION as ASR_CONTEXT_VERSION, corrections
from voice_studio.speech.recognition import recognize
from voice_studio.synthesis.engines import MAX_AUDIO


def compare_recognizers(handler, language, data):
    """
    Validate two candidates from data and compare them on a short visible recording.

    Use handler's trial lock and the recording's language. Raise ValueError for an
    unknown recording, unsupported candidates or an occupied trial slot.
    """
    from voice_studio.mod_runtime import registry
    from voice_studio.mods.benchmark import compare_models

    key = data.get("recording")
    candidates = data.get("candidates")
    if not isinstance(candidates, list) or len(candidates) != 2:
        raise ValueError("Выберите две модели распознавания.")
    for candidate in candidates:
        if (not isinstance(candidate, dict) or set(candidate) != {"id", "capability"}
                or not isinstance(candidate["id"], str)
                or candidate["capability"] not in ("speech.asr", "speech.asr.ru")):
            raise ValueError("Выберите две модели распознавания.")
    studio = handler.server.studio
    if not isinstance(key, str) or not re.fullmatch(r"[a-f0-9]{32}", key):
        raise ValueError("Выбранная запись недоступна.")
    path = studio.media / f"{key}.wav"
    eligible = studio.rows("SELECT 1 FROM recordings WHERE id=? AND language=? AND archived=0 AND seconds<=30",
                           (key, language))
    if not eligible or path.is_symlink() or not path.is_file():
        raise ValueError("Выберите запись до 30 секунд на текущем языке.")
    reference = require_text(data.get("reference"), 500)
    if not handler.server.model_trial.acquire(blocking=False):
        raise ValueError("Сравнение уже выполняется.")
    try:
        return compare_models(registry(), "speech.asr", candidates, path, reference, language=language,
                              include_transcript=True)
    finally:
        handler.server.model_trial.release()


def process_audio(handler, language, data, process=process_wave):
    """
    Use process to render an isolated copy of the visible recording chosen by data.

    Resolve both inputs through handler in language and reject missing or identical
    references with ValueError.
    """
    source = handler.media_path(data.get("id"), language)
    if source is None:
        raise ValueError("Выбранная дорожка недоступна.")
    reference = None
    if data.get("auto") is True:
        reference = handler.media_path(data.get("reference"), language)
        if reference is None or reference == source:
            raise ValueError("Выбери другую дорожку как исходник для авто EQ.")
    with temporary_directory() as folder:
        output = Path(folder) / "processed.wav"
        settings = process(source, reference, output, data)
        handler.file(output, "audio/wav", metadata=settings)


def transcribe(handler, language, recognizer=recognize, correct=corrections):
    """
    Run recognizer on handler's bounded recording and correct the text in language.
    """
    studio = handler.server.studio
    result = recognizer(studio.root, language, handler.body(MAX_AUDIO))
    result["corrections"] = correct(result["text"], language)
    result["contextVersion"] = ASR_CONTEXT_VERSION
    handler.reply(200, result)


def record(handler, language, query):
    """
    Store a user recording in language only after query supplies explicit consent.

    Read the transcript header and bounded audio from handler. Missing consent
    raises ValueError before the body is read.
    """
    studio = handler.server.studio
    if query.get("consent") != ["1"]:
        raise ValueError("Подтвердите право использовать записанный голос.")
    transcript = unquote(handler.headers.get("X-Voice-Transcript", ""))
    prompt = query.get("prompt", [None])[0]
    key = studio.record(language, transcript, handler.body(MAX_AUDIO), int(prompt) if prompt else None,
                        evaluation_only=query.get("evaluation") == ["1"],
                        reference_prompt=query.get("reference_prompt", [None])[0])
    handler.reply(201, {"id": key})


def record_reference_batch(handler, language, query):
    """
    Store the reference batch from handler for language after validating query.

    Missing consent or invalid reference numbers raise ValueError before upload.
    """
    studio = handler.server.studio
    if query.get("consent") != ["1"]:
        raise ValueError("Подтвердите право использовать записанный голос.")
    numbers = query.get("confirmed", [None])[0]
    if numbers is not None and not re.fullmatch(r"[1-8](?:,[1-8]){0,7}", numbers):
        raise ValueError("Некорректные номера реплик.")
    confirmed = {int(value) for value in numbers.split(",")} if numbers is not None else None
    handler.reply(201, studio.record_reference_batch(language, handler.body(MAX_AUDIO), confirmed=confirmed))
