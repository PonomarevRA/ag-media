"""Metadata-only inventory of the existing installed inference adapters.

This inventory checks paths only: it never imports native inference libraries,
loads weights, compiles helpers, contacts a server, or installs dependencies.
"""
from pathlib import Path
from hashlib import sha256
import json
import os
import shutil
import sys

from voice_paths import PROJECT_ROOT, model_path, dependency_path
from voice_studio.speech.transcription_languages import WHISPER_LANGUAGES
from voice_studio.speech.gigaam import GIGAAM_ID, gigaam_ready


def load_catalog(path):
    """Read the JSON-compatible subset of YAML 1.2 shipped with the application."""
    from voice_studio.mods.schema import entrypoint, identifier, relative_path

    data = json.loads(path.read_text(encoding="utf-8"))
    if data["version"] != 1 or not data["models"]:
        raise ValueError("Invalid builtin model catalog")
    records = {}
    for model in data["models"]:
        key = identifier(model["id"])
        identifier(model["capability"])
        entrypoint(model["entrypoint"])
        if model["path"] is not None:
            relative_path(model["path"])
        if key in records or model["group"] not in MODEL_GROUPS:
            raise ValueError(f"Duplicate model ID or invalid group for {key}")
        languages = model.get("languages", [])
        if languages == "whisper":
            languages = WHISPER_LANGUAGES
        elif not isinstance(languages, list) or not all(isinstance(code, str) for code in languages):
            raise ValueError(f"Invalid languages for {key}")
        records[key] = {**model, "languages": tuple(languages)}
    return records


MODEL_GROUPS = {"tts", "asr", "video", "objects", "depth", "cleanup", "audio", "other"}
CATALOG = load_catalog(Path(__file__).with_suffix(".yaml"))
# Preserve the original six-field interface for existing inventory consumers.
MODELS = tuple((key, row["name"], row["capability"], row["path"], row["license"], row["entrypoint"])
               for key, row in CATALOG.items())


def resource_protocol(capability):
    """Separate compatible local artifacts from architecture-independent batch outputs."""
    batch_vision = {'vision.ocr', 'vision.ocr-fallback', 'vision.visual-batch', 'vision.scene-batch', 'vision.person-batch', 'vision.frame-changes'}
    return capability.endswith('-resource') or capability.startswith('prosody.') or (
        capability.startswith('vision.') and capability not in batch_vision)


def installed_path(key, relative):
    """Mirror existing operator overrides and legacy fallback paths without opening weights."""
    overrides = {'whisper-base': 'VOICE_WHISPER_MODEL', 'whisper-small': 'VOICE_WHISPER_SMALL_MODEL',
                 'whisper-recovery': 'VOICE_WHISPER_RECOVERY_MODEL', 'f5': 'VOICE_F5_CHECKPOINT',
                 'coqui': 'VOICE_COQUI_CHECKPOINT'}
    if key in overrides and os.environ.get(overrides[key]):
        return Path(os.environ[overrides[key]]).expanduser()
    if key == "whisper-live" and os.environ.get("VOICE_WHISPER_MODEL"):
        return Path(os.environ["VOICE_WHISPER_MODEL"]).expanduser().with_name(Path(relative).name)
    path = model_path(*relative.split('/')) if relative else None
    if key == 'light-asd' and not path.is_file():
        path = dependency_path('light-asd') / 'upstream/weight/pretrain_AVA_CVPR.model'
    return path


def manifests():
    """Return builtin manifests without opening weights or probing inference runtimes."""
    from voice_studio.mods.contracts import contract_for_capability
    result = []
    for key, name, capability, relative, license_name, entry in MODELS:
        path = installed_path(key, relative)
        ready = path.is_file() if path else bool(shutil.which('ffmpeg'))
        if key.startswith('apple-'):
            ready = sys.platform == 'darwin'
        if key == 'apple-translation':
            from voice_studio.synthesis.apple_translation import adapter_available

            ready = adapter_available()
        if key == 'fish':
            ready = False  # Discovery must never contact the local server.
        if key == 'omnivoice':
            from voice_studio.synthesis.omnivoice import weights_ready
            ready = ready and weights_ready(path.parent)
        if 'builtin.' + key == GIGAAM_ID:
            ready = gigaam_ready()
        adapter_file = PROJECT_ROOT / 'voice_studio' / entry.split(':', 1)[0]
        adapter_hash = sha256(adapter_file.read_bytes()).hexdigest() if adapter_file.is_file() else None
        result.append({'apiVersion': 1, 'id': 'builtin.' + key, 'name': name, 'version': '1.0.0',
                       'description': ('Compatible local model resource; see local-model-resource-v1. ' if resource_protocol(capability) else 'Complete batch result provider. ') + entry,
                       'capabilities': [{'id': capability, 'kind': 'provider', 'default': True}],
                       'settingsSchema': {'type': 'object', 'properties': {}, 'additionalProperties': False},
                       'settings': {}, 'license': license_name,
                       'models': [{'path': str(path) if path else None, 'entrypoint': entry}],
                       'availability': {'ready': ready, 'reason': 'Local artifact/platform present; runtime not probed' if ready else 'Artifact unavailable or service unprobed',
                                        'files': [str(path)] if path else []},
                       'provenance': {'source': 'THIRD-PARTY.md', 'adapter': entry,
                                      'weightsMoved': False, 'downloads': False, 'adapterCodeSha256': adapter_hash,
                                      'protocol': 'local-model-resource-v1' if resource_protocol(capability) else 'named-batch-result-v1'}})
    for item in result:
        key = item['id']
        if key == 'builtin.picodet':
            item['capabilities'][0]['default'] = False
        if key == GIGAAM_ID:
            from voice_studio.core.optional_runtime import runtime_path
            from voice_studio.provision.assets import GIGAAM

            item['description'] = 'Локальное распознавание русского. В режиме Авто язык сначала определяет Whisper.'
            item['availability']['files'] = [*(str(asset.path) for asset in GIGAAM),
                                             str(runtime_path("gigaam") / ".studio-ready")]
        if key == 'builtin.tesseract':
            item['capabilities'].append({'id': 'vision.ocr-fallback', 'kind': 'provider', 'default': False})
        if key == 'builtin.pp-ocrv5':
            from voice_studio.core.optional_runtime import runtime_path
            from voice_studio.provision.assets import PP_OCRV5

            item['description'] = 'PP-OCRv5 Mobile detector + eslav_PP-OCRv5_mobile_rec · CPU'
            item['availability']['files'] = [*(str(asset.path) for asset in PP_OCRV5),
                                             str(runtime_path("pp-ocrv5") / ".studio-ready")]
        if key == 'builtin.apple-translation':
            item['description'] = 'On-device text translation using language packs installed in macOS 26 or later.'
        if key == 'builtin.frame-changes':
            item['defaultEnabled'] = False
            item['description'] = 'Local pixel changes. Assist mode adds split-screen OCR and targeted object checks.'
            item['settings'] = {'mode': 'measure', 'pixelThreshold': 24,
                                'adaptiveThreshold': False, 'compensateCamera': False, 'motionEvidence': False,
                                'sampling': 'baseline', 'ocrBudget': 0, 'interfaceStateOcr': False,
                                'smallUiControls': False, 'objectTrackContinuation': False, 'parallelPrimaryOcr': True,
                                'trafficSignalRecovery': False, 'textTrackContinuation': False,
                                'trackOcr': False}
            item['settingsSchema']['properties'].update({
                'mode': {'type': 'string', 'enum': ['measure', 'objects', 'assist'], 'title': 'Mode'},
                'pixelThreshold': {'type': 'integer', 'minimum': 8, 'maximum': 96,
                                   'title': 'Pixel threshold (8-bit channel)'},
                'adaptiveThreshold': {'type': 'boolean', 'title': 'Адаптивный порог изменений'},
                'compensateCamera': {'type': 'boolean', 'title': 'Компенсация движения камеры'},
                'motionEvidence': {'type': 'boolean', 'title': 'Локальные изменения после стабилизации',
                                   'description': 'Измеряет изменения в выборке кадров с учётом движения камеры и освещения.'},
                'sampling': {'type': 'string', 'enum': ['baseline', 'event', 'event-ocr-reuse', 'stable-events'],
                             'title': 'Отбор кадров и OCR',
                             'enumLabels': ['Базовый', 'Появление и пик', 'Появление, пик и повторное использование OCR',
                                            'События относительно устойчивой области']},
                'interfaceStateOcr': {'type': 'boolean', 'title': 'OCR по состояниям интерфейса'},
                'smallUiControls': {'type': 'boolean', 'title': 'Мелкие элементы интерфейса'},
                'objectTrackContinuation': {'type': 'boolean', 'title': 'Продолжение трека по слабой детекции'},
                'textTrackContinuation': {'type': 'boolean', 'title': 'Продолжение треков надписей',
                                          'description': 'Ведёт рамки после OCR и перечитывает их при потере опоры.'},
                'trackOcr': {'type': 'boolean', 'title': 'Track-OCR (эксперимент)',
                             'description': 'В режиме assist ищет краткие изменения текста и предметов. '
                                            'Для повторного использования результатов включите AG Container и установите PP-OCRv5. '
                                            'Расход памяти и время анализа могут вырасти.'},
                'trafficSignalRecovery': {'type': 'boolean', 'title': 'Мелкие светофоры',
                                          'description': 'Дополнительная проверка цветных областей. Действует и без поиска зон изменений.'},
                'parallelPrimaryOcr': {'type': 'boolean', 'title': 'Параллельный OCR и поиск предметов',
                                       'description': 'Параметр действует и при выключенном поиске зон изменений.'},
                'ocrBudget': {'type': 'integer', 'minimum': 0, 'maximum': 1024,
                              'title': 'Лимит кропов OCR для сцены',
                              'description': '0 сохраняет штатный лимит, а для экспериментальных режимов включает бюджет 256.'},
            })
        if key.startswith('builtin.whisper-'):
            maximum = min(32, max(1, os.cpu_count() or 1))
            languages = CATALOG[key.removeprefix("builtin.")]["languages"]
            item['settings']['language'] = 'auto'
            item['settingsSchema']['required'] = ['language']
            item['settingsSchema']['properties']['language'] = {
                'type': 'string', 'enum': ['auto', *languages],
                'title': 'Язык распознавания',
                'description': 'Применяется, когда язык не задан для отдельной транскрипции.'}
            item['settingsSchema']['properties']['threads'] = {
                'type': 'integer', 'minimum': 1, 'maximum': maximum,
                'title': 'CPU threads',
                'description': 'Optional Whisper CPU thread limit; omit to retain the existing stage default.'}
        if key == 'builtin.sherpa-embedding':
            item['capabilities'].append({'id': 'speech.embedding-resource', 'kind': 'provider', 'default': True})
        if key == 'builtin.chatterbox':
            item['requires'] = ['builtin.s3tokenizer']
        if key == 'builtin.omnivoice':
            from voice_studio.synthesis.omnivoice import STEPS
            item['capabilities'][0]['modelSetting'] = 'quality'
            item['settings']['quality'] = 'quality'
            item['settingsSchema']['properties']['quality'] = {
                'type': 'string', 'title': 'Режим синтеза', 'enum': list(STEPS),
                'enumLabels': ['Качество · 32 шага', 'Проба · 16 шагов']}
        if key == 'builtin.f5':
            item['provenance']['optionalSubmodels'] = ['builtin.f5-accent', 'builtin.vocos']
        if key == 'builtin.pyannote-segmentation':
            item['provenance']['submodels'] = ['builtin.sherpa-embedding']
    for item in result:
        for declaration in item['capabilities']:
            reference = contract_for_capability(declaration['id'])
            if reference is not None:
                declaration['contract'] = reference
            input_reference = contract_for_capability(declaration['id'], direction='input')
            if input_reference is not None:
                declaration['inputContract'] = input_reference
    return result
