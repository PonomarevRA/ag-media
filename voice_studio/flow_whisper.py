"""Language-specific, optional Whisper Base word-timestamp qualification."""
from pathlib import Path
import json
import os
import platform

from . import inference_pilot as policy
from .speech.whisper_assets import BASE_SHA256

WORD_MODE = ["-sow", "-ml", "1"]


def signature(model, binary):
    """Tie measurements to one machine, executable set, pinned Base weights and policy."""
    weights = policy.digest(model)
    if weights != BASE_SHA256:
        raise ValueError("Expected multilingual Whisper Base")
    metal = None
    if platform.system() == "Darwin" and platform.machine() == "arm64" and os.access(policy.METAL, os.X_OK):
        metal = policy.digest(policy.METAL)
    return dict(host=policy.host(), model=weights, cpu=policy.digest(binary), metal=metal,
                code=policy.digest(Path(__file__)), language="hi", mode="word")


def permitted(plan):
    """Reserve four logical processors for non-ASR work when increasing concurrency."""
    for threads in (4, 6, 8):
        if threads <= plan.threads and (threads == 4 or threads + 4 <= plan.threads):
            yield "cpu", threads
    if plan.gpu and plan.threads >= 4 and platform.system() == "Darwin" and platform.machine() == "arm64":
        yield "metal", 4


def candidate(model, binary, plan, *, max_threads=None):
    """Discard stale or unavailable plans. Profiles may specify no commands or paths."""
    if (not policy.enabled() or os.getenv("AG_MEDIA_HI_WHISPER", "auto") != "auto"
            or os.getenv("VOICE_RESOURCE_PROFILE") == "throughput"
            or os.getenv("VOICE_ASR_PARALLEL") == "0"):
        return None
    try:
        profile = json.loads((policy.home()/"whisper-hi.json").read_bytes())
        chosen = profile["selected"]
        if not isinstance(chosen, dict) or profile["signature"] != signature(model, binary):
            return None
        best = None
        for row in [chosen, *profile.get("alternatives", [])]:
            device, threads = row["device"], row["threads"]
            if type(threads) is not int or (device, threads) not in permitted(plan):
                continue
            if device != "cpu" or threads == 4 or (max_threads is not None and threads > max_threads):
                continue
            if row["exact"] is True and row["speedup"] >= 1.10 and row["repeats"] >= 3:
                if best is None or row["speedup"] > best["speedup"]:
                    best = row
        if best:
            return best["device"], best["threads"]
    except (OSError, ValueError, TypeError, KeyError):
        return None
    return None
