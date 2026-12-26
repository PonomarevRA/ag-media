"""Select qualified resident services and bound local work at stage boundaries."""
from dataclasses import dataclass
import os

from voice_studio import hardware_profile, inference_pilot as pilot
from voice_studio.core import weight_plan
from voice_studio.model_manager import MANAGER, available_mib


@dataclass(frozen=True)
class Schedule:
    """Limits for one stage. They do not change frame selection or model quality."""
    ocr: bool
    whisper: bool
    tts: bool
    workers: int
    batch: int
    threads: int
    cache: int
    charge: int


def choose(tuning, plan, free, load):
    """Reserve headroom for the measured job before admitting extra work or idle models."""
    # Tree RSS includes all three services. Charge that entire envelope for detached
    # servers because their SDK lifetime can extend beyond an individual upload.
    remote = tuning.peak if tuning.ocr or tuning.whisper else 0
    comfortable = free >= tuning.peak + weight_plan.runtime_reserve_mib()
    # The one-minute average also counts our own recent analysis. A single busy
    # pass must not serialize the next pass just as the two native lanes become useful.
    busy = load >= plan.threads + max(1, plan.threads // 2)
    parallel = comfortable and not busy
    workers = min(tuning.workers, plan.vision_batch) if parallel and plan.threads >= 4 else 1
    batch = min(12, plan.vision_batch * 4) if comfortable else 4
    cache = tuning.cache if comfortable else min(tuning.cache, 32)
    threads = min(tuning.threads, plan.threads)
    if busy:
        threads = max(1, threads // 2)
    detached = parallel and remote <= plan.resident_mib
    warm = comfortable and tuning.charge + remote <= plan.resident_mib
    return Schedule(tuning.ocr and detached and workers == tuning.workers,
                    tuning.whisper and detached and threads == tuning.threads,
                    tuning.tts and warm, workers, batch, threads, cache, tuning.charge)


def current(stage):
    """Refresh load between stages, never retaining a prior user's input or result."""
    tuning = hardware_profile.read()
    if tuning is None:
        return None
    plan = MANAGER.plan()
    free = min(plan.memory_mib, available_mib(strict=True))
    try:
        load = os.getloadavg()[0]
    except (AttributeError, OSError):
        load = plan.threads * 2
    decision = choose(tuning, plan, free, load)
    pilot.event("hardware_schedule", stage=stage, free_mib=free, load=round(load, 2),
                budget_mib=plan.resident_mib, **vars(decision))
    return decision


def detached_reserve():
    """All managed residents share the remaining pool with the two detached services."""
    tuning = hardware_profile.read()
    if tuning:
        ocr = tuning.ocr and os.getenv("AG_MEDIA_OCR_BATCH") != "0"
        whisper = tuning.whisper and os.getenv("AG_MEDIA_WHISPER_BATCH") != "0"
        if ocr or whisper:
            return tuning.peak
    return 0
