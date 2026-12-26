"""Use local matched comparisons to decide whether keeping a speech worker is worthwhile."""
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
from time import time

from voice_studio import inference_pilot as pilot
from voice_studio.core import synthesis_launch, weight_plan


@dataclass(frozen=True)
class Retention:
    """Keep an approved layout and charge in MiB. A zero charge selects a fresh process."""
    amount: int
    charge: int
    fresh_reserve: int = 0

    @property
    def reserve_mib(self):
        """Keep the profile's working set even if the manager declines retention."""
        return max(self.fresh_reserve, self.charge - self.amount)


def signature(model, python, weights, job):
    """Bind calibration to local assets, device, code and workload class, never the actual text."""
    from voice_studio.core.optional_runtime import runtime_path
    from voice_studio.synthesis.resident import _identity

    asset_id = _identity(model, python, {}, weights, job, calibration=True)
    if not asset_id:
        return None
    package = Path(__file__).resolve().parents[1]
    code = ("synthesis/qualification.py", "synthesis/resident.py", "synthesis/f5_windows.py",
            "synthesis/omnivoice.py", "synthesis/omni_windows.py", "workers/resident_tts.py",
            "workers/model_worker.py", "core/weight_plan.py", "core/synthesis_launch.py",
            "core/synthesis_memory.py")
    hashes = [pilot.digest(package / name) for name in code]
    if model == "omnivoice":
        hashes.append(pilot.digest(runtime_path("mlx") / ".studio-ready"))
    length = len(job.get("text", ""))
    bucket = next((n for n in (40, 160) if length <= n), None)
    if not bucket:
        return None
    quality = job.get("omniQuality", "quality") if model == "omnivoice" else None
    workload = (job.get("language"), quality, bucket)
    values = (pilot.host(), os.getenv("OMP_NUM_THREADS", "4"), asset_id.hex(), hashes, workload)
    return sha256(json.dumps(values).encode()).hexdigest()


def profile_path(model):
    """Use one bounded, machine-local comparison per supported model."""
    return pilot.home() / f"synthesis-{model}-v1.json"


def _winner(sdk, model, layout, data):
    """Compare matched warm and fresh durations for the exact measured layout only."""
    from voice_studio.hardware_schedule import detached_reserve
    from voice_studio.model_manager import MANAGER

    amount, peak = data["weights"], data["peak"]
    if type(amount) is not int or not layout.minimum <= amount <= layout.full:
        return None
    if type(peak) is not int or not 0 < peak <= 2**30 or data["exact"] is not True:
        return None
    if model == "omnivoice" and amount != layout.full:
        return None
    control, warm = data["control"], data["warm"]
    if not isinstance(control, list) or not isinstance(warm, list) or len(control) != len(warm):
        return None
    overhead = max(weight_plan.runtime_reserve_mib(), peak - amount)
    routes = [sdk.Candidate("fresh", model, amount, overhead, timings_ms=control, verified=True),
              sdk.Candidate("retain", model, amount, overhead, timings_ms=warm, verified=True, priority=1)]
    # Compare the two methods within the managed retention envelope. A subsequent
    # lease and a fresh physical sample under the worker lock are still required.
    limit = max(0, MANAGER.plan().resident_mib - detached_reserve())
    total, _ = weight_plan.memory_sample()
    decision = sdk.select(model, routes, available_mib=limit, weight_limit_mib=weight_plan.weight_limit_mib(total))
    pilot.event("synthesis_comparison", model=model, choice=decision.choice, reason=decision.reason,
                estimated_ms=decision.estimated_ms)
    if decision.choice == "retain":
        return Retention(amount, decision.required_mib)
    return Retention(amount, 0, overhead)


def read(model, python, weights, job):
    """Decline missing, expired or incompatible profiles without opening a model."""
    from voice_studio.hardware_profile import MAX_AGE

    if model not in ("f5", "omnivoice") or not weights or Path(weights).suffix != ".safetensors":
        return None
    sdk = synthesis_launch.planner()
    if not sdk or os.getenv("AG_MEDIA_HARDWARE", "auto") != "auto":
        return None
    if os.getenv("AG_MEDIA_FLOW_SCHEDULE", "1") != "1":
        return None
    path = profile_path(model)
    try:
        if not path.is_file() or path.is_symlink() or path.stat().st_size > 4096:
            return None
        data = json.loads(path.read_bytes())
        stamp = data["stamp"]
        if type(stamp) not in (float, int) or not 0 <= time() - stamp <= MAX_AGE:
            return None
        expected = signature(model, python, weights, job)
        if not expected or data["signature"] != expected:
            return None
        layout = weight_plan.calibrate(model, weights, budget=0)
        if layout is None:
            return None
        return _winner(sdk, model, layout, data)
    except (KeyError, TypeError, ValueError, OverflowError, OSError, RecursionError):
        return None
