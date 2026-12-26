"""Local OmniVoice cloning with one transcribed reference per take."""

import hashlib
import re
from pathlib import Path

STEPS = {"quality": 32, "preview": 16}

# Size for cheap status checks, SHA-256 for the pinned install only.
ARTIFACTS = {
    "audio_tokenizer/config.json": (2531, "eefb20806f7104e77c9a5277c9df0f9bb8826b08eb1d4e8ab2b9829b6ef9fac1"),
    "audio_tokenizer/model.safetensors": (805665628, "fe7c5e8785e0a05833e1bfc3e002ec7f55af21e306b2e7154a448c1f54ccfb0d"),
    "audio_tokenizer/preprocessor_config.json": (206, "ae61eea88558608ee2fa86d2aec9fce8d99a5ff75d09cb7651ccce21ae1d9084"),
    "config.json": (2238, "5e359117e13b420c5e0c925d4aba650d624767131f1d1746928f8b850d5dc372"),
    "model.safetensors": (1225189510, "56431e08b3cda725358b507e795955188e9a669833cc05ff1ecbe7cec06a78d3"),
    "model.safetensors.index.json": (20462, "b986e9b62c95b99a9c3aa1a3e9a91bf51b9d9f525e0379fc7fb4b0596c542f4c"),
    "tokenizer.json": (11423986, "408f669b7e2b045fdf54201d815bd364e6667dbd845115da81239c40bc6dcfd1"),
    "tokenizer_config.json": (533, "49f78845596a82bf15c83673794bdf9f76f812b11f60ab6a2239d9be65b00676"),
}


def weights_ready(folder):
    """Check all inference inputs, including the separate audio codec."""
    try:
        for name, (size, _) in ARTIFACTS.items():
            path = folder / name
            if not path.is_file() or path.stat().st_size != size:
                return False
    except OSError:
        return False
    return True


def verify_weights(folder):
    """Reject truncated or substituted assets before completing installation."""
    for name, (_, expected) in ARTIFACTS.items():
        with (folder / name).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected:
            raise ValueError(f"OmniVoice — ошибка проверки SHA-256 для {name}")


def phrases(text, limit=160):
    """Keep normal requests intact and split longer takes at natural boundaries."""
    text = text.strip()
    if not text:
        raise ValueError("Введите текст для озвучки.")
    while len(text) > limit:
        window = text[:limit + 1]
        split = 0
        for pattern in (r'(?<=[.!?…])\s', r'(?<=[,;:])\s', r'\s'):
            for match in re.finditer(pattern, window):
                split = match.start()
            if split:
                break
        if not split:
            raise ValueError("Слишком длинное слово для OmniVoice.")
        yield text[:split].rstrip()
        text = text[split:].lstrip()
    if text:
        yield text


def japanese_prompt(transcript):
    """Recognize Japanese kana without assuming that all CJK text is Japanese."""
    return bool(re.search(r"[ぁ-ゖァ-ヺ]", transcript))


def duration_seconds(estimator, text, transcript, frames, *, russian_dub=False, localized=False):
    """Estimate 25 Hz tokens at the speaker's pace, bounding atypical references."""
    tokens = estimator.estimate_duration(text, transcript, frames)
    typical = estimator.estimate_duration(text, "Nice to meet you.", 25) * 1.15
    if typical <= 0 or tokens <= 0:
        raise ValueError("Проверьте текст реплики и расшифровку образца.")
    duration = max(10, typical * 0.75, min(tokens, typical * 1.35))
    if russian_dub:
        # Give Russian syllables room during generation. Never stretch the finished waveform.
        if localized:
            duration = max(duration, typical * 1.07)
        elif japanese_prompt(transcript):
            duration = max(duration, min(duration * 1.22, typical * 1.10))
    return duration / 25


def reference(job):
    """Require a paired recording and transcript, never generate a random voice."""
    refs = job.get("references") or []
    if not refs or not (refs[0].get("text") or "").strip():
        raise ValueError("Для OmniVoice нужен образец голоса с расшифровкой.")
    path = Path(refs[0].get("path") or "")
    if not path.is_file():
        raise ValueError("Файл образца голоса недоступен.")
    return path, refs[0]["text"].strip()


def _prepare_model(engine, resident):
    """Restore the same-seed MLX state or load a fresh model under the child memory plan."""
    import mlx.core as mx
    from mlx_audio.tts.utils import load_model
    from voice_paths import model_path
    from voice_studio.core.weight_plan import worker_plan

    if engine is not None:
        model, state = engine
        # MLX 0.32 exposes a read-only sequence of mutable arrays.
        for current, saved in zip(mx.random.state, state, strict=True):
            current[:] = saved
        return model, engine, None

    directory = model_path("commercial", "omnivoice", "config.json").parent
    weights = directory / "model.safetensors"
    plan = worker_plan("omnivoice", weights)
    if plan.mode == "staged":
        # The encoder is discarded after the prompt. This model can only render one take.
        mx.set_cache_limit(16 * 1024 ** 2)
        return load_model(directory, lazy=True), None, (weights, plan)

    model = load_model(directory)
    if resident:
        # Save the point just after model initialization, before reading the prompt.
        engine = model, tuple(mx.random.state)
    return model, engine, None


def _clear_prompt_caches(model, estimator):
    """Decline reuse if this tokenizer or estimator lacks a known cache reset."""
    backend = getattr(model.text_tokenizer, "backend_tokenizer", None)
    clear_words = getattr(getattr(backend, "model", None), "_clear_cache", None)
    clear_characters = getattr(getattr(estimator, "_get_char_weight", None), "cache_clear", None)
    if clear_words is None or clear_characters is None:
        return False
    clear_words()
    clear_characters()
    return True


def render(job, *, resident=False, engine=None):
    """Encode fresh prompt tokens and optionally return the full model for same-seed reuse."""
    path, transcript = reference(job)
    parts = list(phrases(job["text"]))
    steps = STEPS[job.get("omniQuality", "quality")]
    import mlx.core as mx
    import numpy as np
    import soundfile as sf
    from mlx_audio.tts.models.omnivoice.duration import RuleDurationEstimator
    from mlx_audio.tts.models.omnivoice.utils import create_voice_clone_prompt

    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    if len(samples) < rate * 0.35 or not np.isfinite(samples).all() or np.max(np.abs(samples)) < 1e-4:
        raise ValueError("Для OmniVoice нужен слышимый образец речи.")
    mx.random.seed(job["seed"])

    model, engine, staged = _prepare_model(engine, resident)
    if model.audio_tokenizer is None or model.text_tokenizer is None:
        raise ValueError("Не удалось загрузить токенизаторы OmniVoice.")
    tokens = create_voice_clone_prompt(str(path), tokenizer=model.audio_tokenizer, ref_text=transcript)
    if tokens.shape[0] == 0:
        raise ValueError("Не удалось извлечь голос из образца.")
    if staged:
        from voice_studio.synthesis.omni_windows import after_prompt
        after_prompt(model, tokens, *staged)
    estimator = RuleDurationEstimator()
    russian_dub = job.get("omniRussianDub", False) and job["language"] == "ru"
    prompt = job["references"][0]
    localized = prompt.get("russianReferenceCue") is not None or prompt.get("russianProfileReference", False)
    if russian_dub and (localized or japanese_prompt(transcript)):
        # Keep sampling independent of initialization and of the prompt encoder.
        mx.random.seed(job["seed"])
    audio = []
    for part in parts:
        duration = duration_seconds(estimator, part, transcript, tokens.shape[0],
                                    russian_dub=russian_dub, localized=localized)
        results = model.generate(part, language=job["language"], ref_tokens=tokens,
                                 ref_text=transcript, duration_s=duration, num_steps=steps)
        chunks = [np.asarray(result.audio, dtype=np.float32).reshape(-1) for result in results]
        if not chunks or not all(chunk.size and np.isfinite(chunk).all() for chunk in chunks):
            raise ValueError("OmniVoice вернула пустой или некорректный звук.")
        if audio:
            audio.append(np.zeros(round(model.sample_rate * 0.15), dtype=np.float32))
        audio.extend(chunks)
    wave = np.concatenate(audio)
    peak = float(np.max(np.abs(wave)))
    if peak < 1e-5:
        raise ValueError("OmniVoice вернула тишину.")
    wave /= max(1.0, peak / 0.98)
    sf.write(job["output"], wave, model.sample_rate, subtype="PCM_16")
    if engine is not None and _clear_prompt_caches(model, estimator):
        return engine
