"""Machine-local qualification for the optional Studio inference services."""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import time

from voice_paths import model_path
from voice_studio import inference_pilot as pilot
from voice_studio.core import host_limits
from voice_studio.core.media_resources import resource_override

NAME = "hardware-v1.json"
MAX_AGE = 30 * 86400


@dataclass(frozen=True)
class Tuning:
    """Qualified services, measured tree peak and worker charge in MiB."""
    ocr: bool
    whisper: bool
    tts: bool
    peak: int
    charge: int
    workers: int
    threads: int
    cache: int

    def __post_init__(self):
        """Reject invalid profiles instead of coercing settings from JSON."""
        for flag in (self.ocr, self.whisper, self.tts):
            if type(flag) is not bool:
                raise ValueError("Expected a boolean service choice")
        for number, limit in ((self.peak, 2**30), (self.charge, 2**30), (self.workers, 2),
                              (self.threads, 4), (self.cache, 256)):
            if type(number) is not int or not 1 <= number <= limit:
                raise ValueError("Invalid hardware bound")


def signature():
    """Bind a run to this host, local code, runtimes and actual model file versions."""
    from voice_studio.core.optional_runtime import runtime_path
    from voice_studio.speech.whisper_assets import whisper_base_model, whisper_cli
    from voice_studio.synthesis.omnivoice import ARTIFACTS

    package = Path(__file__).parent
    paths = [whisper_base_model(), whisper_cli(), pilot.accelerator_dir() / "scene-ocr",
             pilot.accelerator_dir() / "whisper-batch.dylib", runtime_path("mlx") / ".studio-ready"]
    paths.extend(model_path("commercial", "omnivoice", name) for name in ARTIFACTS)
    stamps = []
    from voice_studio.core.container_sdk import module_file, sdk_root
    sdk = sdk_root()
    if sdk is not None:
        names = ("launch",) if os.name == "nt" else ("resident", "resident_batch")
        paths.extend(module_file(sdk, name) for name in names)
    for path in paths:
        info = path.stat()
        stamps.append((info.st_dev, info.st_ino, info.st_size, info.st_ctime_ns, info.st_mtime_ns))
    code = ("hardware_profile.py", "hardware_schedule.py", "model_manager.py", "service_pool.py",
            "core/container_sdk.py", "core/service_endpoints.py", "inference_queue.py",
            "vision/scene_ocr.py", "vision/scene_ocr_reuse.py", "vision/ocr_session.py",
            "vision/ocr_batch.py", "speech/recognition.py", "speech/whisper_client.py",
            "speech/whisper_service.py", "synthesis/resident.py", "synthesis/omnivoice.py")
    hashes = [pilot.digest(package / name) for name in code]
    threads = resource_override("VOICE_CPU_BUDGET", host_limits.slots())
    memory = resource_override("VOICE_MEMORY_MIB", host_limits.memory()[0])
    return sha256(json.dumps([pilot.host(), threads, memory, stamps, hashes]).encode()).hexdigest()


def save(path, tuning, stamp):
    """Publish only bounded metrics and a digest, never a media identifier or a command."""
    data = dict(schema=1, signature=signature(), stamp=stamp, tuning=asdict(tuning))
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            output.write(json.dumps(data, allow_nan=False).encode())
            output.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def read():
    """Uncalibrated and incompatible installations keep their ordinary execution routes."""
    if (not pilot.enabled() or os.getenv("AG_MEDIA_HARDWARE", "auto") != "auto"
            or os.getenv("AG_MEDIA_FLOW_SCHEDULE", "1") != "1" or os.name != "posix"):
        return None
    path = pilot.home() / NAME
    try:
        if not path.is_file() or path.is_symlink() or path.stat().st_size > 4096:
            return None
        data = json.loads(path.read_bytes())
        stamp = data["stamp"]
        if (type(stamp) not in (float, int) or not 0 <= time() - stamp <= MAX_AGE
                or type(data["schema"]) is not int or data["schema"] != 1
                or data["signature"] != signature()):
            return None
        return Tuning(**data["tuning"])
    except (OSError, TypeError, KeyError, ValueError, RecursionError, OverflowError):
        return None
