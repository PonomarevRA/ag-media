"""Render a single dry dubbed utterance from a bounded local audio or video excerpt."""

from time import monotonic
import wave

from voice_studio.graph.media_graph_ingest import SPEECH_WINDOW_MS, input_window, probe_source
from voice_studio.mod_runtime import mod_scope
from voice_studio.synthesis import video_dub as dub
from voice_studio.synthesis.dub_voice_profiles import MAX_CLIP_MS, MIN_CLIP_MS


def _excerpt(source, track, cue, output):
    """Seek on the source clock and decode just the selected interval as a mono prompt."""
    start = max(track["startMs"], cue["startMs"])
    end = cue["endMs"]
    if start >= end:
        raise ValueError("В интервале реплики нет звуковой дорожки.")
    dub.ffmpeg([*input_window(source, start, end), "-map", f"0:{track['index']}", "-vn", "-sn",
                "-t", f"{(end - start) / 1000:.3f}", "-ac", "1", "-ar", str(dub.RATE),
                "-c:a", "pcm_s16le", str(output)])
    with wave.open(str(output), "rb") as audio:
        if not audio.getnframes():
            raise ValueError("В интервале реплики нет звука.")
        window = dub.source_speech_window(audio, cue["startMs"], end, start, dub.RATE)
        return window, audio.getnframes() * 1000 // dub.RATE


def _prompt(source, metadata, duration, track, cue, path, decoded_ms):
    """Condition on one complete utterance of the selected speaker, with no profile writes."""
    reference = cue
    if metadata.get("referenceCue") is not None:
        options = {"sourceLanguage": metadata["sourceLanguage"], "cues": [metadata["referenceCue"]]}
        rows, _ = dub.clean_cues(options, duration, require_text=False)
        reference = rows[0]
        if reference["speaker"] != cue["speaker"]:
            raise ValueError("Нужен образец голоса того же спикера.")
    length = reference["endMs"] - reference["startMs"]
    if not MIN_CLIP_MS <= length <= MAX_CLIP_MS or reference["startMs"] < track["startMs"]:
        raise ValueError("Выбери голосовой профиль или чистый образец спикера от 0,8 до 16 секунд.")
    if reference is not cue:
        path = path.with_name("reference.wav")
        _, decoded_ms = _excerpt(source, track, reference, path)
    if decoded_ms < MIN_CLIP_MS:
        raise ValueError("Недостаточно звука для образца голоса. Выбери голосовой профиль.")
    return {"path": str(path), "text": reference["sourceText"]}


def _preview_input(metadata, voice_prompts):
    """Use a request-local routing key only for an unassigned line that supplies its own voice."""
    rows = metadata.get("cues")
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
        raise ValueError("Для прослушивания выбери одну реплику.")
    row = rows[0]
    if row.get("speaker") is not None:
        return metadata
    if voice_prompts or metadata.get("referenceCue") is not None:
        raise ValueError("Сначала укажи спикера для другого образца голоса.")
    # Never write this key to the original transcript or share it between utterances.
    return {**metadata, "cues": [{**row, "speaker": 1}]}


@mod_scope
def build_dub_preview(source, metadata, folder, *, voice_prompts=None):
    """Share the export slot, voice provider and cue fitting without building an entire track."""
    metadata = _preview_input(metadata, voice_prompts)
    if not dub.SLOT.acquire(blocking=False):
        raise ValueError("Сейчас создаётся другая дорожка. Дождись завершения.")
    try:
        info = probe_source(source)
        track = next((s for s in info["streams"] if s["kind"] == "audio"), None)
        if track is None:
            raise ValueError("В файле нет звуковой дорожки.")
        cues, _ = dub.clean_cues(metadata, info["durationMs"])
        cue = cues[0]
        if cue["endMs"] - cue["startMs"] > SPEECH_WINDOW_MS:
            raise ValueError("Для прослушивания раздели реплику на части до двух минут.")
        if voice_prompts and set(voice_prompts) != {cue["speaker"]}:
            raise ValueError("Профиль должен соответствовать спикеру реплики.")
        model = dub.dub_provider()
        if model in dub.MODELS and not dub.ready(model):
            raise ValueError(f"Локальная модель {dub.MODELS[model]} недоступна.")
        path = folder / "cue.wav"
        window, decoded_ms = _excerpt(source, track, cue, path)
        if not voice_prompts:
            prompt = _prompt(source, metadata, info["durationMs"], track, cue, path, decoded_ms)
            voice_prompts = {cue["speaker"]: prompt}
        pcm, *_ = dub.render_cue(cue, 1, voice_prompts, window, folder, monotonic() + 180)
        output = folder / "preview.wav"
        with dub.open_pcm(output) as audio:
            audio.writeframes(pcm)
        return output
    finally:
        dub.SLOT.release()
