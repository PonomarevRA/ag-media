"""Coordinate optional video work with speech and the remaining face windows of one upload."""
import os
from time import monotonic

from voice_studio import inference_pilot as pilot
from voice_studio.core.analysis_cancel import check_cancelled
from voice_studio.stream_resources import target_mib


def enabled():
    """Leave ordinary desktop, staged inference and explicit opt-outs untouched."""
    return (os.getenv("AG_DAG_BALANCE") == "1" and target_mib() > 0
            and os.getenv("VOICE_VIDEO_PARALLEL", "1") == "1"
            and os.getenv("AG_MEDIA_FLOW_SCHEDULE", "1") == "1")


def capacity(state, tasks, speaking):
    """Re-evaluate available resources as lanes finish, without reserving them twice."""
    from ag_container.overlap_budget import overlap_plan
    from voice_studio.model_manager import MANAGER

    budget = MANAGER.plan()
    lanes = sum(not task.done() for task in tasks)
    width = state.get("speech_width") or 2
    return overlap_plan(budget.threads, budget.resident_mib, target_mib(),
                        lanes, width, speaking, max_proposals=2 if budget.overlap else 0)


def admit(state, position, label):
    """Wait only on an optional thread. Give up immediately when required work is ready."""
    if not enabled():
        return True
    tasks = state["tasks"]
    started = monotonic()
    speech = state["speech_done"]
    while not state["cancel"].is_set() and not all(t.done() for t in tasks):
        check_cancelled()
        speaking = not (speech.is_set() or state["done"].is_set())
        plan = capacity(state, tasks, speaking)
        if plan.proposals > position:
            pilot.event("overlap_admit", proposal=label, speaking=speaking, slots=plan.proposals,
                        waited_ms=round((monotonic() - started) * 1000))
            return True
        # The timer is a cancellation fallback, never a wait in the foreground.
        state["cancel"].wait(.075)
    pilot.event("overlap_skip", proposal=label, reason="foreground")
    return False


def speech_threads(requested, *, diarization=None):
    """Cap a default CPU command when face detection shares its CPU allowance."""
    if not enabled() or os.getenv("AG_MEDIA_ASR_BUDGET", "1") != "1":
        return requested
    from voice_studio.vision.early_activity import CURRENT

    state = CURRENT.get()
    if not state or not state.get("scene_requested") or state.get("taken"):
        return requested
    plan = capacity(state, state["tasks"], True)
    allowed = min(requested, plan.whisper_threads)
    if (os.getenv("AG_DAG_AUDIO_RESERVE") == "1" and diarization is not None
            and not diarization.done() and state.get("speech_width")):
        from voice_studio import flow_schedule
        from voice_studio.model_manager import MANAGER

        # Count both diarization and decoding while their CPU demand overlaps
        # with YuNet. Never change running native pools or caller-supplied limits.
        free = flow_schedule.whisper_capacity(MANAGER.plan().threads, state)
        allowed = min(allowed, max(1, free))
    pilot.event("overlap_speech", threads=allowed, ceiling=plan.whisper_threads)
    return allowed
