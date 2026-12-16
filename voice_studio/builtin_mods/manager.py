"""Build a path-free inventory and explain recommendations without starting inference."""

from pathlib import Path
import stat
import sys

from voice_studio.core.media_resources import host_memory_mib, resource_override
from voice_studio.app.first_run import missing_tools
from voice_studio.mods import ModError
from voice_studio.mods.schema import identifier
from voice_studio.provision import jobs
from voice_studio.speech.whisper_assets import BASE_BYTES
from voice_studio.synthesis.apple_translation import supported_platform

from .catalog import CATALOG


def _group(capability):
    """Classify third-party providers without trusting package-supplied paths."""
    if capability in {"vision.depth", "vision.objects"}:
        return capability.split(".")[1]
    if capability in {"audio.denoise", "audio.separation", "audio.background"}:
        return "cleanup"
    if capability.startswith("speech.asr"):
        return "asr"
    if capability.startswith(("synthesis.", "prosody.")):
        return "tts"
    if capability.startswith("vision."):
        return "video"
    if capability.startswith(("speech.", "audio.")):
        return "audio"
    return "other"


def _local_bytes(key, manifest):
    """Sum local artifact bytes, excluding runtime markers and unrelated checkpoints."""
    paths = manifest["availability"].get("files", [])
    if not paths or key == "s3tokenizer":
        return None
    try:
        if key == "omnivoice":
            from voice_studio.synthesis.omnivoice import ARTIFACTS
            files = [Path(paths[0]).parent / name for name in ARTIFACTS]
        elif key in {"qwen", "chatterbox"}:
            directory = Path(paths[0]).parent
            files = [*directory.glob("*.safetensors"), *directory.glob("speech_tokenizer/*.safetensors")]
        else:
            files = [Path(path) for path in paths if Path(path).name != ".studio-ready"]
        total = 0
        for path in files:
            try:
                info = path.stat()
            except (FileNotFoundError, NotADirectoryError):
                continue
            if stat.S_ISREG(info.st_mode):
                total += info.st_size
        return total or None
    except OSError:
        # Files can be replaced while the settings page is refreshing.
        return None


def _weight_hint(model):
    """Estimate uninstalled weights from pinned asset sizes, never from model names."""
    if model["id"] == "omnivoice":
        from voice_studio.synthesis.omnivoice import ARTIFACTS
        return sum(size for size, _ in ARTIFACTS.values())
    if model["id"] == "whisper-base":
        return BASE_BYTES
    group = jobs.GROUPS.get(model.get("installGroup"))
    if not group:
        return None
    if model["id"] in {"gigaam-v4", "zipformer"}:
        return sum(asset.size for asset in group.assets)
    for asset in group.assets:
        if asset.name == model["path"]:
            return asset.size
    return None


def _installation(model, manifest, states):
    """Reuse the installer's platform and prerequisite checks once per shared group."""
    key = model["id"]
    install = model.get("installGroup")
    if install:
        if install not in states:
            group = jobs.GROUPS[install]
            try:
                ready = jobs.group_ready(install, group)
            except (ImportError, OSError, TypeError, ValueError):
                # An incomplete local environment or damaged metadata must not hide other models.
                ready = False
            states[install] = jobs.supported(group), ready
        return states[install]
    if key == "fish":
        return None, None  # The server is never contacted during discovery.
    ready = manifest["availability"]["ready"]
    if key.startswith("whisper-"):
        return True, ready and not missing_tools()
    if key == "apple-translation":
        return supported_platform(), ready
    if key.startswith("apple-"):
        return sys.platform == "darwin", ready
    return None, ready


def _imported_file(provider, manifest, data_dir):
    """Stat only the installer's private path, never a path supplied by a package."""
    provenance = manifest.get("provenance")
    if data_dir is None or not isinstance(provenance, dict) or provider["origin"] != "user":
        return None, None
    expected = provenance.get("bytes")
    if type(expected) is not int or expected <= 0 or not provenance.get("sha256"):
        return None, None
    root = Path(data_dir) / "weights"
    folder = root / identifier(provider["id"])
    filename = "model.bin" if provider["capability"] == "speech.asr" else "model.onnx"
    path = folder / filename
    if manifest.get("requirements", {}).get("files") != [str(path)]:
        return None, None
    try:
        if root.is_symlink() or folder.is_symlink() or path.is_symlink() or not path.is_file():
            return None, False
        size = path.stat().st_size
    except OSError:
        return None, False
    # The adapter verifies the full SHA-256 at execution time.
    return size, size == expected


def _metadata(provider, manifest, states, data_dir):
    """Distinguish bundled records, private checkpoint imports and unknown mods."""
    capability = provider["capability"]
    key = provider["id"].removeprefix("builtin.")
    if provider["origin"] != "builtin" or key not in CATALOG:
        size, installed = _imported_file(provider, manifest, data_dir)
        return dict(group=_group(capability), sizeBytes=size, installed=installed, compatible=None,
                    memoryMiB=None, languages=[], installGroup=None)
    model = CATALOG[key]
    compatible, installed = _installation(model, manifest, states)
    size = _local_bytes(key, manifest)
    # This is a weight-only budget hint. Activations and runtime overhead are unknown.
    weight_bytes = size if installed and size else _weight_hint(model) or size
    unit = 1024 * 1024
    mib = (weight_bytes + unit - 1) // unit if weight_bytes else None
    return dict(group=model["group"], engineFamily=model.get("engineFamily"),
                sizeBytes=size, installed=installed, compatible=compatible,
                memoryMiB=mib, languages=list(model["languages"]), installGroup=model.get("installGroup"))


def _exclusion(row, task, language, budget):
    """Return the first unmet condition, leaving unrelated providers visible."""
    if task and task not in {row["group"], row["capability"]}:
        return "Другая задача"
    if row["compatible"] is False:
        return "Платформа не поддерживается"
    if not row["enabled"]:
        return "Провайдер выключен или недоступен"
    if language and row["languages"] and language not in row["languages"]:
        return "Язык не поддерживается"
    if language and row["group"] in {"tts", "asr"} and not row["languages"]:
        return "Поддержка языка не подтверждена"
    if row["memoryMiB"] and row["memoryMiB"] > budget:
        return f"Размер весов превышает бюджет {budget} МиБ"
    if row["capability"].endswith("-resource") or row["capability"].startswith("prosody."):
        return "Вспомогательный ресурс"
    if row["origin"] == "user" and row["installed"]:
        return "Совместимость импортированной модели не проверена"
    if row["installed"] is None:
        return "Установка не проверена"
    if not row["installed"] and not row["installGroup"]:
        return "Требуется ручная установка"
    return ""


def _priority(row):
    """Prefer installed models and explicit choices, then smaller known weights."""
    return (not row["installed"], not row["selected"], row["memoryMiB"] or float("inf"), row["id"])


def enrich_catalog(compact, full, *, language=None, task=None, memory_mib=None, data_dir=None):
    """Return a new provider list with one suggestion per capability, without changing settings.

    Task accepts a group or capability. Memory is a MiB budget for weight size only.
    Missing values stay unknown, including third-party installation and compatibility.
    """
    budget = memory_mib
    if budget is None:
        budget = resource_override("VOICE_MEMORY_MIB", host_memory_mib())
    if type(budget) is not int or budget <= 0:
        raise ModError("Ожидается положительный бюджет памяти в МиБ")
    if language is not None and not isinstance(language, str):
        raise ModError("Ожидается код языка")
    if task is not None and not isinstance(task, str):
        raise ModError("Ожидается название задачи")
    language = (language or "").strip().lower()
    language = language.replace("_", "-").split("-", 1)[0]
    if language == "auto":
        language = ""
    manifests = {row["id"]: row["manifest"] for row in full["mods"] if "manifest" in row}
    providers = []
    states = {}
    best = {}
    for provider in compact["providers"]:
        metadata = _metadata(provider, manifests[provider["id"]], states, data_dir)
        row = dict(provider, **metadata, recommended=False)
        providers.append(row)
        row["reason"] = _exclusion(row, task, language, budget)
        if row["reason"]:
            continue
        row["reason"] = "Подходит для задачи"
        capability = row["capability"]
        if capability not in best or _priority(row) < _priority(best[capability]):
            best[capability] = row
    for row in best.values():
        row["recommended"] = True
        parts = ["Установлено" if row["installed"] else "Доступно для установки"]
        if language and language in row["languages"]:
            parts.append(language.upper())
        if row["memoryMiB"]:
            parts.append(f'веса ≈ {row["memoryMiB"]} МиБ при бюджете {budget} МиБ')
        else:
            parts.append("размер весов неизвестен")
        row["reason"] = " · ".join(parts)
    return {**compact, "providers": providers}
