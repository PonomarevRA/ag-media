"""Calibrate a reusable transformer prefix and one live block from local tensor sizes."""
from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path

from voice_studio.core.host_limits import MIB
from voice_studio.core.media_resources import host_memory_mib, resource_override


@dataclass(frozen=True)
class WeightPlan:
    """All sizes refer to weights. Process RSS also includes runtime and working buffers."""
    mode: str
    budget: int
    full: int
    minimum: int
    retained: int
    layers: int

    def check(self):
        """Reject impossible requests before starting a large allocation."""
        if self.mode == "blocked":
            raise insufficient_memory(self.minimum, self.budget)


def insufficient_memory(minimum, available):
    """Return the same public failure from the launcher and the isolated worker."""
    return ValueError(f"Для поэтапной загрузки весов нужно от {minimum} МиБ, доступно {available} МиБ.")


def runtime_reserve_mib():
    """Allow additional space per worker for longer takes and large activation buffers."""
    value = os.getenv("AG_MEDIA_RUNTIME_RESERVE_MIB", "")
    if len(value) <= 8 and value.isascii() and value.isdecimal():
        return max(1024, int(value))
    return 1024


def weight_limit_mib(total):
    """Apply configured ceilings to the physical or cgroup weight allowance."""
    limit = resource_override("VOICE_MEMORY_MIB", total // 2)
    return resource_override("AG_MEDIA_WEIGHT_MIB", limit)


def memory_sample():
    """Read process-visible capacity and current reclaimable memory in MiB."""
    from voice_studio.core.synthesis_launch import planner
    from voice_studio.model_manager import available_mib

    total = host_memory_mib()
    return total, min(total, available_mib(strict=planner() is not None))


def budget_mib():
    """Recheck physical memory and worker-specific ceilings before loading weights."""
    total, free = memory_sample()
    return min(weight_limit_mib(total), max(0, free - runtime_reserve_mib()))


def supports_f5(device, architecture):
    """Only the local CPU DiT adapter can release each block synchronously."""
    return device == "cpu" and architecture in {"F5TTS_Base", "F5TTS_v1_Base"}


def worker_plan(model, path):
    """Recheck live memory after process startup and log only numeric plan data."""
    from voice_studio.inference_pilot import event

    plan = calibrate(model, path)
    if plan:
        event("weight_plan", model=model, **vars(plan))
        plan.check()
    return plan


def preflight(model, path):
    """Expose a budget failure to the caller before worker diagnostics become private."""
    if path and Path(path).is_file():
        plan = calibrate(model, path)
        if plan:
            plan.check()


def catalog_plan(key, paths, budget=None):
    """
    Preview supported synthesis weights without exposing paths or loading a runtime.

    Args:
        key: Builtin synthesis model ID.
        paths: Installed model files, with the primary checkpoint first.
        budget: Optional simulated weight ceiling in MiB. Omit for live headroom.

    Returns:
        A staged, full or blocked forecast, or None for an unsupported layout.
    """
    if not paths or key not in {"f5", "omnivoice"}:
        return None
    path = Path(paths[0])
    if key == "f5":
        architecture = os.getenv("VOICE_F5_ARCHITECTURE", "F5TTS_Base")
        if not supports_f5(os.getenv("VOICE_F5_DEVICE", "cpu"), architecture):
            return None
    else:
        path = path.parent / "model.safetensors"
    details = {"budgetSource": "simulation"}
    try:
        if budget is None:
            from voice_studio.core.synthesis_memory import preview

            layout = calibrate(key, path, budget=0)
            if layout is None:
                return None
            budget, details = preview(key, path, layout)
        plan = calibrate(key, path, budget)
    except (OSError, ValueError, RecursionError):
        # A partial install must not give a provider a staged recommendation.
        return None
    if plan is None:
        return None
    return dict(mode=plan.mode, minimumMiB=plan.minimum, fullMiB=plan.full,
                budgetMiB=plan.budget, retainedLayers=plan.retained, totalLayers=plan.layers, **details)


def _mib(size):
    """Round up once, after summing bytes."""
    return (size + MIB - 1) // MIB


def fit(budget, shared, blocks, *, separate=0, retained_aux=0):
    """Plan two phases. Keep a prefix only if any subsequent block still fits."""
    if type(budget) is not int or budget < 0:
        raise ValueError("Invalid weight budget")
    if shared < 0 or not blocks or min(blocks) <= 0 or not 0 <= retained_aux <= separate:
        raise ValueError("Invalid weight layout")
    full = _mib(shared + sum(blocks) + separate)
    fixed = shared + retained_aux
    minimum = _mib(max(separate, fixed + max(blocks)))
    kept = 0
    if budget >= full:
        mode, kept = "full", len(blocks)
    elif budget < minimum:
        mode = "blocked"
    else:
        mode = "staged"
        # A large early block need not be reserved a second time once resident.
        suffix_peak = [0] * (len(blocks) + 1)
        for index in reversed(range(len(blocks))):
            suffix_peak[index] = max(blocks[index], suffix_peak[index + 1])
        for index, size in enumerate(blocks):
            if fixed + size + suffix_peak[index + 1] > budget * MIB:
                break
            fixed += size
            kept += 1
    return WeightPlan(mode, budget, full, minimum, kept, len(blocks))


def tensor_spans(path):
    """Yield name, byte size, dtype and absolute byte offset from a bounded safetensors index.

    Exhaust the iterator before using any ranges so the final file size is checked.
    """
    with path.open("rb") as stream:
        length = int.from_bytes(stream.read(8), "little")
        if not 2 <= length <= 4 * MIB:
            raise ValueError("Invalid tensor header")
        header = json.loads(stream.read(length))
    if not isinstance(header, dict):
        raise ValueError("Invalid tensor index")
    spans = []
    for name, info in header.items():
        if name == "__metadata__":
            continue
        offsets = info.get("data_offsets") if isinstance(info, dict) else None
        if not isinstance(offsets, list) or len(offsets) != 2 or any(type(v) is not int for v in offsets):
            raise ValueError("Invalid tensor range")
        spans.append((*offsets, name, info.get("dtype")))
    cursor = 0
    for start, end, name, dtype in sorted(spans):
        if cursor != start or end <= start:
            raise ValueError("Overlapping or missing weights")
        yield name, end - start, dtype, 8 + length + start
        cursor = end
    if cursor + 8 + length != path.stat().st_size:
        raise ValueError("Incomplete checkpoint")


@lru_cache(maxsize=16)
def _tensor_inventory(path, stamp):
    """Cache names and payload size only after the entire index and file length agree."""
    if not path.is_file():
        raise ValueError("Expected a checkpoint file")
    names = set()
    total = 0
    for name, size, _, _ in tensor_spans(path):
        names.add(name)
        total += size
    if not names:
        raise ValueError("Empty checkpoint")
    return frozenset(names), total


def tensor_inventory(path):
    """Validate a local checkpoint header, invalidating cached results on replacement."""
    info = path.stat()
    stamp = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
    return _tensor_inventory(path, stamp)


@lru_cache(maxsize=16)
def _layout(model, path, stamp):
    """Cache only byte counts for the current file identity, never tensor data."""
    prefix = "llm.layers." if model == "omnivoice" else "ema_model.transformer.transformer_blocks."
    blocks = {}
    shared = 0
    for name, size, dtype, _ in tensor_spans(path):
        if not name.startswith(prefix):
            shared += size
            continue
        number, _, key = name[len(prefix):].partition(".")
        if not key or not number.isdecimal() or dtype != ("BF16" if model == "omnivoice" else "F32"):
            raise ValueError("Unsupported transformer layout")
        index = int(number)
        blocks[index] = blocks.get(index, 0) + size
    if not blocks or sorted(blocks) != list(range(len(blocks))):
        raise ValueError("Missing transformer layers")
    return shared, tuple(blocks[i] for i in range(len(blocks)))


def calibrate(model, path, budget=None):
    """Offer staged execution only for supported local adapters with known auxiliary weights."""
    if not path:
        return None
    path = Path(path)
    if model not in {"omnivoice", "f5"} or path.suffix != ".safetensors":
        return None
    info = path.stat()
    stamp = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
    shared, blocks = _layout(model, path, stamp)
    if budget is None:
        budget = budget_mib()
    if model == "f5":
        # Reserve the local Vocos checkpoint and its filter buffers.
        return fit(budget, shared + 64 * MIB, blocks)
    # Only quantizer, fc2 and acoustic decoder remain after the reference pass.
    codec = path.parent / "audio_tokenizer/model.safetensors"
    return fit(budget, shared, blocks, separate=codec.stat().st_size, retained_aux=96 * MIB)
