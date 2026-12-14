"""Resource-aware admission for overlapping face preparation with speech recognition."""
import os
from voice_studio import inference_pilot as policy
from voice_studio.core.media_resources import resource_override


def enabled():
    """Only pilot processes can opt into cross-model scheduling."""
    return policy.enabled() and os.getenv("AG_MEDIA_FLOW_SCHEDULE", "1") == "1"


def can_prepare(plan):
    """Leave headroom for speech, diarization and the independent source-clock scan."""
    return (enabled() and os.getenv("AG_MEDIA_PRELOAD_FACES", "1") == "1"
            and plan.overlap and plan.threads >= 12 and plan.resident_mib >= 6144
            and os.getenv("VOICE_YUNET_SAMPLING", "dense") == "dense")


def shared_speech_width(plan, lanes):
    """Budget speculative detector lanes while Whisper, diarization and video decoding overlap."""
    if not enabled() or os.getenv("AG_MEDIA_ASR_BUDGET", "1") != "1":
        return None
    # Leave four slots for baseline Whisper, two for diarization and two for video.
    capacity = max(1, (plan.threads - 8) // lanes)
    return resource_override("VOICE_YUNET_WORKERS", min(capacity, plan.vision_batch))


def whisper_capacity(threads, activity):
    """Use only unfinished speculative lanes. Preserve the legacy budget outside shared decoding."""
    width = activity.get("speech_width")
    if width is None:
        return threads - 2 * len(activity["workers"]) - 2
    active = sum(not task.done() for task in activity["tasks"])
    return max(0, threads - width * active - 4)


def face_workers(plan, lanes, ceiling, *, preparing):
    """Split detector jobs across processes without changing any backend thread policy."""
    if not enabled():
        return ceiling
    # Reserve the greater share for speech while it is active. During normal scoring
    # keep capacity available for tracking and the native decoder in each lane.
    reserved = max(6, (plan.threads + 1) // 2) if preparing else lanes
    slots = max(1, (plan.threads - reserved) // lanes)
    width = min(slots, ceiling, plan.vision_batch)
    if preparing:
        width = resource_override("AG_MEDIA_PREPARE_WIDTH", width)
    policy.event("flow_schedule", stage="face-prepare" if preparing else "face-scan",
                 lanes=lanes, workers=width, cpu=plan.threads, reserved=reserved,
                 resident_mib=plan.resident_mib)
    return width


def current_lanes():
    """Read only the private child-process hint, clamped to the supported fan-out."""
    if "AG_MEDIA_FLOW_FACE_LANES" not in os.environ:
        return 1
    return resource_override("AG_MEDIA_FLOW_FACE_LANES", 3)
