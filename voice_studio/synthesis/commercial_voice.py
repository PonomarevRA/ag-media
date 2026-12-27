"""Pinned local MLX checkpoints for reference-based voice synthesis."""

from voice_studio.mod_runtime import model_resource, worker_environment

from functools import lru_cache
import json
import os
import subprocess
import sys
from time import monotonic

from voice_paths import PROJECT_ROOT as ROOT, model_path
from voice_studio.core.weight_plan import tensor_inventory
from voice_studio.core.worker_process import worker_command
from voice_studio.synthesis import qualification, resident
from voice_studio.synthesis.worker_watchdog import run_worker
from voice_studio.core.synthesis_memory import worker_slot
from voice_studio.core.optional_runtime import runtime_environment, runtime_ready

PYTHON = ROOT / ".engines" / "mlx-tts" / "bin" / "python"
MODELS = {"qwen": "Qwen3-TTS 0.6B", "chatterbox": "Chatterbox Multilingual V3",
          "omnivoice": "OmniVoice BF16"}
REVISIONS = {
    "omnivoice": ("mlx-community/OmniVoice-bfloat16", "6119f7072580cc30c3cbdf496269216b03ad9742"),
    "qwen": ("mlx-community/Qwen3-TTS-12Hz-0.6B-Base-4bit", "0d6bb6fe33f92d47a507e23b9148940e8366ab5b"),
    "chatterbox": ("mlx-community/chatterbox-multilingual-v3", "03565773edd72e949572557597af8063bb49a18a"),
    "s3tokenizer": ("mlx-community/S3TokenizerV2", "e0c9886f0e1c35ae85b1f27277416fb19fc72bec"),
}


@lru_cache(maxsize=24)
def _read_metadata(path, stamp):
    """Parse model metadata once per file version, retaining no large vocabulary maps."""
    data = json.loads(path.read_bytes())
    if not isinstance(data, dict) or not data:
        raise ValueError("Invalid model metadata")
    return data if path.name == "model.safetensors.index.json" else True


def _metadata(path):
    """Reject missing or oversized metadata before reading a local installation."""
    info = path.stat()
    if not path.is_file() or not 0 < info.st_size <= 16 * 1024**2:
        raise ValueError("Invalid model metadata size")
    return _read_metadata(path, (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))


def _qwen_weights(directory):
    """Match each shard against the Qwen index and verify the independent speech codec."""
    index = _metadata(directory / "model.safetensors.index.json")
    mapping = index.get("weight_map")
    metadata = index.get("metadata", {})
    if not isinstance(mapping, dict) or not mapping or not isinstance(metadata, dict):
        return ()
    shards = {}
    for tensor, filename in mapping.items():
        if (not isinstance(filename, str) or not filename.endswith(".safetensors")
                or "/" in filename or "\\" in filename or ":" in filename):
            return ()
        shards.setdefault(filename, set()).add(tensor)
    total = 0
    for filename, expected in shards.items():
        names, size = tensor_inventory(directory / filename)
        if names != expected:
            return ()
        total += size
    if "total_size" in metadata and metadata["total_size"] != total:
        return ()
    tensor_inventory(directory / "speech_tokenizer/model.safetensors")
    for name in ("vocab.json", "tokenizer_config.json", "speech_tokenizer/config.json"):
        _metadata(directory / name)
    merges = directory / "merges.txt"
    if not merges.is_file() or not merges.stat().st_size:
        return ()
    return (*[directory / name for name in sorted(shards)], directory / "speech_tokenizer/model.safetensors")


def _chatterbox_weights(directory, hub):
    """Follow the pinned S3 tokenizer cache links and check both weight files."""
    repo, revision = REVISIONS["s3tokenizer"]
    cache = hub / ("models--" + repo.replace("/", "--"))
    selected = (cache / "refs" / "main").read_text().strip()
    if hub == model_path("commercial", "hub") and selected != revision:
        return ()
    # A mod may provide a separate cache. Never use a path as a snapshot ID.
    if len(selected) != 40 or any(c not in "0123456789abcdef" for c in selected):
        return ()
    snapshot = cache / "snapshots" / selected
    _metadata(directory / "tokenizer.json")
    _metadata(snapshot / "config.json")
    tensor_inventory(directory / "model.safetensors")
    tensor_inventory(snapshot / "model.safetensors")
    return directory / "model.safetensors", snapshot / "model.safetensors"


def weight_files(model, hub=None):
    """Resolve exactly the checkpoint and speech codec used by a full-load MLX worker."""
    directory = model_path("commercial", model, "config.json").parent
    _metadata(directory / "config.json")
    if model == "qwen":
        return _qwen_weights(directory)
    if model == "chatterbox":
        return _chatterbox_weights(directory, hub or model_path("commercial", "hub"))
    return ()


def ready(model):
    """Keep damaged installs out of the catalog without loading tensor payloads."""
    if model not in MODELS or not (PYTHON.is_file() or runtime_ready("mlx")):
        return False
    if model == "omnivoice":
        from voice_studio.synthesis.omnivoice import weights_ready

        return weights_ready(model_path("commercial", model, "config.json").parent)
    try:
        return bool(weight_files(model))
    except (OSError, ValueError, RecursionError):
        # Incomplete files can be visible while the installer is still downloading.
        return False


def generate(model, job_json, timeout):
    """Render offline, including any resident request and memory wait in the timeout."""
    weights = model_path("commercial", model, "model.safetensors") if model == "omnivoice" else None
    hub_path = model_path('commercial', 'hub')
    if model == 'chatterbox':
        repo, revision = REVISIONS['s3tokenizer']
        reference = hub_path / ('models--' + repo.replace('/', '--')) / 'refs' / 'main'
        hub_path = model_resource('synthesis.tokenizer-resource', 'builtin.s3tokenizer', reference).parents[2]
    hub = str(hub_path)
    env = dict(os.environ, HF_HOME=hub, HF_HUB_CACHE=hub,
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    interpreter = sys.executable if runtime_ready("mlx") else PYTHON
    env = runtime_environment("mlx", worker_environment(env))
    deadline = monotonic() + timeout
    measured = qualification.read(model, interpreter, weights, json.loads(job_json)) if weights else None
    if resident.try_generate(model, interpreter, weights, env, job_json, deadline, measured=measured):
        return
    layout = None
    if model in {"chatterbox", "qwen"}:
        from voice_studio.core.full_weight_launch import prepare

        weights, layout = prepare(model, hub_path, for_execution=True)
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise ValueError(f"{MODELS[model]} превысила время синтеза. Повторите дубль.")
    with worker_slot(model, weights, env, remaining, layout=layout, measured=measured) as (worker_env, remaining):
        process = run_worker(
            worker_command(interpreter, "voice_studio.workers.commercial_voice_worker", model),
            model_name=MODELS[model], input=job_json, text=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            env=worker_env, timeout=remaining,
        )
    if process.returncode:
        print(f"{MODELS[model]} failed: {process.stderr[-2500:]}", flush=True)
        raise ValueError(f"{MODELS[model]} не завершила синтез. Подробности в терминале.")
