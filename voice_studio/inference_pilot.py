"""Local Studio inference policy. Never take an executable path from a profile."""
import hashlib
import json
import os
from time import monotonic_ns
import platform
import subprocess
from functools import lru_cache
from pathlib import Path
from threading import Lock

from voice_paths import application_data, model_path

ROOT = Path(__file__).resolve().parents[2]
METAL = ROOT / "bin/whisper-metal"
MODELS = ("ggml-base.bin", "ggml-small-q5_1.bin", "ggml-large-v3-turbo-q5_0.bin")
_LOG = Lock()


def accelerator_dir():
    """Resolve bundled helpers inside Resources or use the checkout's private build directory."""
    if ROOT.name == "Resources" and ROOT.parent.name == "Contents":
        return ROOT / "bin"
    return Path(__file__).resolve().parents[1] / "build" / "accelerators"


def configure_studio():
    """Initialize the Studio process before starting threads and child workers."""
    active = os.environ.setdefault("AG_MEDIA_PILOT", "1")
    if active != "1":
        os.environ["AG_MEDIA_SHARED_DECODE"] = "0"
        return
    os.environ.setdefault("AG_MEDIA_PILOT_HOME", str(application_data() / "Acceleration" / "v1"))
    from voice_studio.core import container_sdk
    if (container_sdk.STUDIO / "ag_container/VERSION").is_file():
        os.environ.setdefault("AG_CONTAINER_ADAPTIVE", "auto")
    from voice_studio import service_pool
    service_pool.configure()
    os.environ.setdefault("AG_MEDIA_SHARED_DECODE", "1")


def enabled():
    """Keep library imports neutral and inherit the server policy in workers."""
    return os.getenv("AG_MEDIA_PILOT") == "1"


def home():
    """Separate the machine-specific calibration from application data."""
    return Path(os.getenv("AG_MEDIA_PILOT_HOME", ROOT / "var"))


def event(name, **fields):
    """Emit operational events without audio, text or request payloads."""
    path = os.getenv("AG_MEDIA_PILOT_EVENTS")
    if not enabled() or not path:
        return
    try:
        with _LOG, open(path, "a", encoding="utf-8") as log:
            print(json.dumps(dict(event=name, clock_ns=monotonic_ns(), **fields)), file=log)
    except (OSError, ValueError, TypeError):
        pass


def idle_seconds():
    """Bound residency even for invalid overrides."""
    try:
        seconds = float(os.getenv("AG_MEDIA_PILOT_IDLE_SECONDS", "60"))
        if 0.05 <= seconds <= 3600:
            return seconds
    except ValueError:
        pass
    return 60


@lru_cache(maxsize=1)
def host():
    """Invalidate the profile after a hardware, OS or interpreter change."""
    from voice_studio.core import host_limits
    from voice_studio.core.media_resources import resource_override
    info = [platform.platform(), platform.python_version(), platform.machine(), host_limits.cpu_identity(),
            resource_override("VOICE_CPU_BUDGET", host_limits.slots()),
            resource_override("VOICE_MEMORY_MIB", host_limits.memory()[0])]
    if platform.system() == "Darwin":
        try:
            info.append(subprocess.check_output(
                ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string", "hw.memsize", "hw.model"],
                text=True, stderr=subprocess.DEVNULL, timeout=3))
        except (OSError, subprocess.SubprocessError):
            info.append("restricted")
    return hashlib.sha256(json.dumps(info).encode()).hexdigest()


@lru_cache(maxsize=32)
def _digest(path, stamp):
    """Cache hashes by file identity so hot requests avoid rereading weights."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(path):
    """Refresh the fingerprint when a file is replaced or modified."""
    st = path.stat()
    return _digest(path, (st.st_dev, st.st_ino, st.st_ctime_ns, st.st_mtime_ns, st.st_size))


def profile():
    """Return no tuning when the local measurement is missing or stale."""
    if enabled():
        try:
            data = json.loads((home() / "profile.json").read_text())
            if isinstance(data, dict) and data.get("schema") == 1 and data.get("host") == host():
                return data
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return {}


def giga_stamp():
    """Key thread tuning by the installed ONNX model metadata."""
    from voice_studio.core.model_artifacts import GIGAAM_FILES
    stamps = []
    for name in GIGAAM_FILES:
        stat = model_path("gigaam-v4", name).stat()
        stamps.append([stat.st_size, stat.st_mtime_ns])
    return stamps


def threads(requested):
    """Preserve explicit lower budgets and never exceed the requested concurrency."""
    limit = max(1, min(8, int(requested or 4)))
    if limit == 4:
        data = profile()
        n = data.get("gigaam_threads")
        try:
            if type(n) is int and n in (1, 2, 4) and data.get("giga_stamp") == giga_stamp():
                return n
        except OSError:
            pass
    return limit


def whisper_binary(model):
    """Accept only a calibrated local binary and the exact tested weight pair."""
    if not enabled() or os.getenv("AG_MEDIA_PILOT_DEVICE", "auto") != "auto":
        return None
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return None
    from voice_studio.speech.whisper_assets import whisper_cli
    model = Path(model)
    if model.name not in MODELS or not os.access(METAL, os.X_OK):
        return None
    try:
        entry = profile()["whisper"][model.name]
        if (entry["approved"] is True and entry["metal"] == digest(METAL)
                and entry["cpu"] == digest(whisper_cli()) and entry["weights"] == digest(model)):
            return METAL
    except (KeyError, OSError, TypeError):
        pass
    return None


def sound_helper(source):
    """Reuse the bundled Swift build only on matching systems with unchanged source."""
    if not enabled() or os.getenv("AG_MEDIA_PILOT_SOUND") == "stock":
        return None
    return bundled_helper(source, "audio-scene")


def bundled_helper(source, name):
    """Match the native helper to its exact source, OS and architecture."""
    if platform.system() != "Darwin" or not enabled() or name not in ("audio-scene", "scene-ocr"):
        return None
    target = ROOT / "bin" / name
    try:
        meta = json.loads(target.with_suffix(".json").read_bytes())
        if (os.access(target, os.X_OK) and meta["machine"] == platform.machine()
                and meta["release"] == platform.release() and meta["source"] == digest(source)
                and meta["executable"] == digest(target)):
            return target
    except (OSError, KeyError, TypeError, ValueError):
        pass
    return None
