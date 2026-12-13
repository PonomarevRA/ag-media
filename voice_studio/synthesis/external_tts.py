"""Opt-in VoiceStudio speech over loopback HTTP. Only text and saved voice IDs leave Studio."""

from http.client import HTTPConnection, HTTPException
from io import BytesIO
import json
import os
from pathlib import Path
import re
import struct
from tempfile import NamedTemporaryFile
import wave


MAX_AUDIO = 24 * 1024 * 1024
MAX_LIST = 1024 * 1024
_BASE = re.compile(r"http://(127\.0\.0\.1|localhost|\[::1\])(?::([0-9]{1,5}))?/v1/?", re.I)


class ExternalTTSError(RuntimeError):
    """User-facing failures never quote provider responses, URLs, tokens or synthesis input."""


def _endpoint():
    """Pin localhost to a literal IP and scope each key to its own provider override."""
    if "AG_MEDIA_TTS_BASE_URL" in os.environ:
        url = os.environ["AG_MEDIA_TTS_BASE_URL"]
        token = os.getenv("AG_MEDIA_TTS_API_KEY", "local")
    elif "VOICESTUDIO_BASE_URL" in os.environ:
        url = os.environ["VOICESTUDIO_BASE_URL"]
        token = os.getenv("VOICESTUDIO_API_KEY", "local")
    else:
        url = "http://127.0.0.1:3900/v1"
        token = os.getenv("AG_MEDIA_TTS_API_KEY", os.getenv("VOICESTUDIO_API_KEY", "local"))
    match = _BASE.fullmatch(url.strip())
    if not match or not 1 <= int(match[2] or 80) <= 65535:
        raise ExternalTTSError("Укажите локальный AG_MEDIA_TTS_BASE_URL вида http://127.0.0.1:3900/v1.")
    if token and not re.fullmatch(r"[!-~]{1,4096}", token):
        raise ExternalTTSError("Проверьте ключ локального сервера синтеза.")
    return ("::1" if match[1] == "[::1]" else "127.0.0.1"), int(match[2] or 80), token


def uses_voicestudio_protocol() -> bool:
    """Only the native protocol accepts per-take seeds and a language hint."""
    return os.getenv("AG_MEDIA_TTS_PROTOCOL", "voicestudio") == "voicestudio"


def configured() -> bool:
    """Validate settings without probing or starting a server."""
    try:
        _endpoint()
        return True
    except ExternalTTSError:
        return False


def _request(route, payload=None):
    """Send one bounded request directly, without environment proxies or HTTP redirects."""
    host, port, token = _endpoint()
    speech = payload is not None
    limit = MAX_AUDIO if speech else MAX_LIST
    connection = HTTPConnection(host, port, timeout=180 if speech else 2)
    headers = {"Accept": "audio/wav" if speech else "application/json"}
    if token:
        headers["Authorization"] = "Bearer " + token
    body = None
    if speech:
        headers["Content-Type"] = "application/json"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    try:
        connection.request("POST" if speech else "GET", "/v1/" + route, body, headers)
        with connection.getresponse() as response:
            if response.status != 200:
                raise ExternalTTSError(f"Локальный сервер синтеза вернул HTTP {response.status}.")
            expected = response.length
            if expected is not None and not 0 <= expected <= limit:
                raise ExternalTTSError("Ответ локального сервера превышает лимит.")
            data = response.read(limit + 1)
            if len(data) > limit or (expected is not None and len(data) != expected):
                raise ExternalTTSError("Неверный размер ответа локального сервера синтеза.")
            return data
    except (HTTPException, OSError, ValueError):
        raise ExternalTTSError("Не удалось получить ответ локального сервера синтеза.") from None
    finally:
        connection.close()


def _label(value):
    """Keep printable, bounded IDs and display names from provider-controlled JSON."""
    if isinstance(value, str) and 0 < len(value) <= 256 and value.isprintable():
        return value.strip()
    return ""


def _identifier(value, *, voice):
    """Keep local IDs and model namespaces, rejecting paths, URLs and transcription aliases."""
    identifier = _label(value)
    if len(identifier) > 128 or identifier.startswith(("/", "~", ".")) or "\\" in identifier or "://" in identifier:
        return ""
    if voice and "/" in identifier:
        return ""
    transcription = ("whisper", "faster-whisper", "mlx-whisper", "gpt-4o-transcribe", "gpt-4o-mini-transcribe")
    if not voice and (".." in identifier.split("/") or identifier.lower().startswith(transcription)):
        return ""
    return identifier


def validated_options(data) -> dict:
    """Validate persisted model and voice selections before any work or network access."""
    if not isinstance(data, dict) or data.keys() - {"model", "voice", "instructions", "speed"}:
        raise ValueError("Разрешены только параметры model, voice, instructions и speed.")
    model = _identifier(data.get("model"), voice=False)
    voice = _identifier(data.get("voice"), voice=True)
    if not model or not voice:
        raise ValueError("Укажите ID модели и голоса длиной до 128 символов.")
    instructions = data.get("instructions", "")
    if not isinstance(instructions, str) or len(instructions) > 500 or "\x00" in instructions:
        raise ValueError("Укажите инструкции текстом до 500 символов.")
    options = {"model": model, "voice": voice, "instructions": instructions.strip()}
    speed = data.get("speed", 1)
    if type(speed) not in (int, float) or not .25 <= speed <= 4:
        raise ValueError("Выберите темп от 0,25 до 4.")
    if speed != 1:
        options["speed"] = speed
    return options


def _catalog(route):
    """Keep an empty catalog distinct from an unavailable or incompatible endpoint."""
    try:
        data = json.loads(_request(route))
    except (ExternalTTSError, ValueError, RecursionError):
        return None
    key = "models" if route == "models" else "voices"
    if isinstance(data, list):
        return {key: data}
    if not isinstance(data, dict):
        return None
    rows = data.get(key, data.get("data"))
    if isinstance(rows, list):
        data[key] = rows
        return data
    if route == "audio/voices" and isinstance(data.get("engines"), list):
        return data
    return None


def _language(value):
    """Keep language codes, including regional variants, without guessing a locale."""
    code = _label(value)
    return code if re.fullmatch(r"(?:[a-zA-Z]{2,3}|multi)(?:[-_][a-zA-Z0-9]{2,8}){0,3}", code) else ""


def _submodel_details(item):
    """Keep VoiceStudio's selection separate from its optional list of engine variants."""
    details = {}
    active = _identifier(item.get("active_model_id"), voice=False)
    if active:
        details["active_model_id"] = active
    rows = item.get("curated_models")
    if not isinstance(rows, list):
        return details
    variants = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        key = _identifier(row.get("key"), voice=False)
        if not key or key in variants:
            continue
        variant = {"key": key, "label": _label(row.get("label")) or key}
        repo = _identifier(row.get("repo_id"), voice=False)
        if repo:
            variant["repo_id"] = repo
        variants[key] = variant
        if len(variants) >= 64:
            break
    if variants:
        details["curated_models"] = list(variants.values())
    return details


def _engine_details(item):
    """Keep independent probe, selection and residency facts without forwarding diagnostics."""
    details = _submodel_details(item)
    for key in ("available", "active", "installed", "loaded", "supports_cloning", "supports_instruct",
                "supports_emotion", "supports_voice_design"):
        if isinstance(item.get(key), bool):
            details[key] = item[key]
    evidence = item.get("execution_evidence")
    if "loaded" not in details and isinstance(evidence, dict):
        state = evidence.get("evidence_state")
        if state in ("loaded", "subprocess_loaded_provider_unreported", "not_loaded"):
            details["loaded"] = state != "not_loaded"
    if item.get("routing_status") in ("accelerated", "cpu_fallback", "cpu_only"):
        details["routing_status"] = item["routing_status"]
    device = _label(item.get("effective_device"))
    if re.fullmatch(r"[a-zA-Z0-9_.:-]{1,48}", device):
        details["effective_device"] = device
    if item.get("instruct_vocabulary") in ("tags", "freeform"):
        details["instruct_vocabulary"] = item["instruct_vocabulary"]
    codes = item.get("catalogue_language_codes") or item.get("languages") or item.get("supported_languages")
    if isinstance(codes, list):
        languages = {}
        for raw in codes:
            code = _language(raw)
            if code:
                languages[code] = None
            if len(languages) >= 1024:
                break
        if languages:
            details["languages"] = list(languages)
    presets = item.get("preset_voices")
    if isinstance(presets, list):
        voices = []
        for raw in presets:
            preset = _identifier(raw, voice=True)
            if preset:
                voices.append(preset)
            if len(voices) >= 512:
                break
        if voices:
            details["preset_voices"] = voices
        if item.get("default_voice") in voices:
            details["default_voice"] = item["default_voice"]
    return details


def _voice_details(item):
    """A profile's recorded language describes its reference, not the engine's full coverage."""
    details = {}
    if item.get("type") in ("profile", "openai_alias", "preset"):
        details["type"] = item["type"]
    language = _language(item.get("language"))
    if language:
        details["language"] = language
    return details


def _entries(rows, *, voice):
    """Expose usable TTS rows only, giving explicit unavailability priority over duplicate IDs."""
    if not isinstance(rows, list):
        return []
    found = {}
    excluded = set()
    for item in rows:
        if isinstance(item, str):
            item = {"id": item}
        if not isinstance(item, dict):
            continue
        raw_id = item.get("voice_id" if voice else "engine_id") or item.get("id")
        identity = _identifier(raw_id, voice=voice)
        if not identity or identity in excluded:
            continue
        metadata = item.get("voicestudio")
        if (item.get("available") is False or item.get("routing_status") == "unavailable"
                or (isinstance(metadata, dict) and metadata.get("kind") == "stt")):
            excluded.add(identity)
            found.pop(identity, None)
            continue
        if identity in found or len(found) >= 512:
            continue
        name = _label(item.get("display_name")) or _label(item.get("name")) or identity
        details = _voice_details(item) if voice else _engine_details(item)
        found[identity] = {"id": identity, "name": name, **details}
    return list(found.values())


def discover() -> dict:
    """Prefer one VoiceStudio inventory call and fetch only missing catalogs from fallback routes."""
    inventory = _catalog("audio/voices")
    engines = (inventory or {}).get("engines")
    voices = (inventory or {}).get("voices")
    # A nonempty inventory may consist solely of unavailable engines. A fallback list
    # of aliases must not route users back to engines the native probe just rejected.
    fallback = None if isinstance(engines, list) and engines else _catalog("models")
    profiles = None if isinstance(voices, list) and voices else _catalog("voices")
    if inventory is None and fallback is None and profiles is None:
        raise ExternalTTSError("Каталог локального сервера недоступен. Проверьте запуск сервера и ключ.")
    if fallback:
        engines = fallback["models"]
    if profiles:
        voices = profiles["voices"]
    return {"models": _entries(engines, voice=False), "voices": _entries(voices, voice=True)}


def _validate_wav(data):
    """Reject truncated, empty and unsupported PCM before the postprocessor sees the file."""
    try:
        with wave.open(BytesIO(data), "rb") as wav:
            channels = wav.getnchannels()
            frames = wav.getnframes()
            if (channels not in (1, 2) or wav.getsampwidth() != 2 or not 8000 <= wav.getframerate() <= 192000
                    or not 0 < frames <= len(data) // (2 * channels)):
                raise ExternalTTSError("Нужен непустой WAV PCM 16 бит, моно или стерео.")
            # Seek to the last declared frame instead of copying the entire PCM payload.
            wav.setpos(frames - 1)
            if len(wav.readframes(1)) != channels * 2:
                raise ExternalTTSError("Сервер вернул неполный WAV.")
    except ExternalTTSError:
        raise
    except (wave.Error, EOFError, ValueError, OSError, RuntimeError, struct.error):
        raise ExternalTTSError("Сервер вернул повреждённый или неподдерживаемый WAV PCM 16 бит.") from None


def synthesize(text: str, output: Path, *, model: str, voice: str, language: str,
               instructions: str = "", seed: int | None = None, speed: float = 1) -> Path:
    """Render a saved provider voice into a caller-owned file, replacing it only on success."""
    try:
        options = validated_options({"model": model, "voice": voice, "instructions": instructions, "speed": speed})
    except ValueError as exc:
        raise ExternalTTSError(str(exc)) from None
    if not isinstance(text, str) or not text.strip() or len(text) > 4096:
        raise ExternalTTSError("Укажите текст длиной от 1 до 4096 символов.")
    instructions = options.pop("instructions")
    payload = {**options, "input": text, "response_format": "wav"}
    native = uses_voicestudio_protocol()
    if instructions:
        payload["instruct" if native else "instructions"] = instructions
    if native and language and language != "auto":
        payload["language"] = language
    if native and seed is not None:
        if type(seed) is not int:
            raise ExternalTTSError("Параметр seed должен быть целым числом.")
        payload["seed"] = seed
    data = _request("audio/speech", payload)
    _validate_wav(data)
    output = Path(output)
    target = NamedTemporaryFile(dir=output.parent, suffix=".wav", delete=False)
    temp = Path(target.name)
    try:
        with target:
            target.write(data)
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    return output
