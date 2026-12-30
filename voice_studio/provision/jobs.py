"""Coordinate explicit builtin model installs requested from Studio settings."""

from dataclasses import dataclass
from functools import cache
import platform
import subprocess
import sys
from threading import Lock, Thread

from voice_paths import MODELS_DIR, dependency_path
from voice_studio.app.first_run import missing_tools, prepare_tools
from voice_studio.core.optional_runtime import runtime_ready, sherpa_ready
from voice_studio.core.workspace_lock import workspace_lock
from voice_studio.provision.assets import (DEPTH_ANYTHING, DUB_BACKGROUND, GIGAAM, LIGHT_ASD,
                                           MEDIAPIPE, PICODET, PP_OCRV5, SOUNDS, SPEAKERS, VISION, install_assets)
from voice_studio.provision.runtime import install_runtime
from voice_studio.speech.whisper_assets import install_base, whisper_base_model
from voice_studio.vision.depth_anything import RUNTIME as DEPTH_RUNTIME


@dataclass(frozen=True)
class ModelGroup:
    """Describe a task and its files without accepting caller-supplied commands."""

    assets: tuple = ()
    runtime: str = ""
    voice: bool = False


GROUPS = {
    "transcription": ModelGroup(),
    "gigaam": ModelGroup(GIGAAM, "gigaam"),
    "speakers": ModelGroup(SPEAKERS, "sherpa"),
    "sounds": ModelGroup(SOUNDS, "sherpa"),
    "vision": ModelGroup(VISION, "vision"),
    "picodet": ModelGroup(PICODET, "vision"),
    "pp-ocrv5": ModelGroup(PP_OCRV5, "pp-ocrv5"),
    "depth-anything": ModelGroup(DEPTH_ANYTHING, DEPTH_RUNTIME),
    "mediapipe": ModelGroup(MEDIAPIPE, "mediapipe"),
    "light-asd": ModelGroup(LIGHT_ASD, "light-asd"),
    "dub-background": ModelGroup(DUB_BACKGROUND, "dub-background"),
    "qwen": ModelGroup(runtime="mlx", voice=True),
    "chatterbox": ModelGroup(runtime="mlx", voice=True),
    "omnivoice": ModelGroup(runtime="mlx", voice=True),
}


@cache
def _macos_major():
    """The OS release is stable for the process lifetime. Never cache installed models here."""
    return platform.mac_ver()[0].split(".")[0]


def supported(group):
    """Use the platforms with binary wheels for each pinned runtime."""
    machine = platform.machine().lower()
    major = _macos_major() if sys.platform == "darwin" else ""
    apple_silicon = sys.platform == "darwin" and machine == "arm64" and major.isdecimal()
    if group.runtime in {"light-asd", "gigaam", "pp-ocrv5"}:
        if sys.version_info[:2] not in {(3, 12), (3, 13)}:
            return False
        return ((apple_silicon and int(major) >= 14)
                or (sys.platform in {"linux", "win32"} and machine in {"x86_64", "amd64"}))
    if group.runtime == "mediapipe":
        return apple_silicon or (sys.platform in {"linux", "win32"} and machine in {"x86_64", "amd64"})
    if group.runtime == "dub-background":
        return sys.version_info[:2] in {(3, 12), (3, 13)} and apple_silicon and int(major) >= 26
    return not group.voice or (apple_silicon and int(major) >= 26)


def group_ready(key, group):
    """Describe actual file and runtime prerequisites for the normal inference path."""
    if key == "transcription":
        return whisper_base_model().is_file() and not missing_tools() and initial_background_ready()
    if group.voice:
        from voice_studio.synthesis.commercial_voice import ready
        return ready(key) and (key != "qwen" or initial_background_ready())
    if key == "dub-background":
        from voice_studio.synthesis.dub_background import separator_ready
        return separator_ready() and all(asset.present() for asset in group.assets)
    if key in {"light-asd", "depth-anything"} and not group_ready("vision", GROUPS["vision"]):
        return False
    runtime = sherpa_ready() if group.runtime == "sherpa" else runtime_ready(group.runtime)
    if group.runtime == "vision" and not runtime:
        from voice_studio.vision.video_revolver import LEGACY_PYTHON, VISION as legacy_vision
        runtime = LEGACY_PYTHON.is_file() and (legacy_vision / "cv2").is_dir()
    return runtime and all(asset.present() for asset in group.assets)


def initial_background_ready():
    """Require the dubbing background pack only on supported platforms."""
    group = GROUPS["dub-background"]
    return not supported(group) or group_ready("dub-background", group)


def install_initial_background(progress):
    """Provision HDemucs for supported users as part of their first model install."""
    if not initial_background_ready():
        install_group("dub-background", GROUPS["dub-background"], progress)


def install_group(key, group, progress):
    """Install the capability's dependencies and weight files in dependency order."""
    if key == "transcription":
        progress("runtime")
        prepare_tools()
        install_base(lambda received, total: progress("weights", received, total))
        install_initial_background(progress)
        return
    if key in {"light-asd", "depth-anything"} and not group_ready("vision", GROUPS["vision"]):
        install_group("vision", GROUPS["vision"], progress)
    if group.runtime != "sherpa" or not sherpa_ready():
        progress("runtime")
        install_runtime(group.runtime)
    if group.voice:
        from .voice_weights import install_voice

        install_voice(key, progress)
        if key == "qwen":
            install_initial_background(progress)
    else:
        install_group_assets(group.assets, progress)


def install_group_assets(assets, progress):
    """Count a fixed Hub pack cumulatively, keeping archive transfers on their own scale."""
    offsets = {}
    total = 0
    for asset in assets:
        if asset.resumable:
            offsets[asset.name] = total
            total += asset.size

    def report(name, received, size):
        """Separate transfers that can safely pause from non-resumable dependencies."""
        if name in offsets:
            progress("transfer", offsets[name] + received, total, name)
        else:
            progress("weights", received, size, name)

    install_assets(assets, report, before_publish=lambda: progress("publishing"))


class _Cancelled(RuntimeError):
    """Stop before publication while preserving verified files and resumable prefixes."""


class ModelInstalls:
    """Keep one background installation and its visible status per studio process."""

    def __init__(self):
        self._state = {}
        self._active = None
        self._cancel = False
        self._lock = Lock()

    def inventory(self):
        """Read statuses without opening model weights or contacting providers."""
        with self._lock:
            items = []
            for key, group in GROUPS.items():
                row = {"id": key, "supported": supported(group), "ready": group_ready(key, group),
                       **self._state.get(key, {})}
                items.append(row)
            return {"active": self._active, "items": items}

    def start(self, key):
        """Start only a known builtin group and coalesce a repeated click."""
        if not isinstance(key, str) or key not in GROUPS:
            raise ValueError("Неизвестный набор моделей.")
        group = GROUPS[key]
        if not supported(group):
            raise ValueError("Набор не поддерживается на этой платформе.")
        with self._lock:
            if self._active == key or group_ready(key, group):
                return
            if self._active:
                raise ValueError("Дождитесь завершения текущей установки.")
            self._cancel = False
            self._active = key
            self._state[key] = {"stage": "runtime"}
        Thread(target=self._run, args=(key, group), name=f"model-install-{key}", daemon=True).start()

    def cancel(self, key):
        """Pause a matching resumable transfer only while it is safe to interrupt."""
        with self._lock:
            if not isinstance(key, str) or key != self._active or self._state[key]["stage"] != "transfer":
                raise ValueError("Загрузка уже завершена.")
            self._cancel = True
            self._state[key]["stage"] = "cancelling"

    def _run(self, key, group):
        """Publish stage updates and release the slot after either result."""
        def progress(stage, received=None, total=None, artifact=None):
            """Observe cancellation under the lock protecting the publication boundary."""
            with self._lock:
                if self._cancel:
                    raise _Cancelled()
                self._state[key] = {"stage": stage, "received": received, "total": total, "artifact": artifact}

        error = None
        paused = False
        try:
            guard = dependency_path("model-install")
            guard.mkdir(mode=0o700, parents=True, exist_ok=True)
            with workspace_lock(guard):
                install_group(key, group, progress)
            if not group_ready(key, group):
                raise ValueError("Проверка готовности модели после установки не прошла.")
        except _Cancelled:
            paused = True
            error = "Загрузка приостановлена. Скачанные данные сохранены."
        except BlockingIOError:
            error = "Установка уже выполняется в другом окне студии."
        except (subprocess.SubprocessError, OSError, ValueError) as exc:
            print(f"Model install {key}: {exc}", flush=True)
            error = str(exc)[:300] if isinstance(exc, ValueError) else "Установка прервалась. Повторите попытку."
        except Exception as exc:
            print(f"Model install {key}: {exc}", flush=True)
            error = "Установка прервалась. Повторите попытку."
        finally:
            with self._lock:
                self._state[key] = {"error": error, "paused": paused} if error else {}
                self._active = None
