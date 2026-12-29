"""Estimate how much speculative scene work can overlap speech and face preparation."""
from dataclasses import dataclass


@dataclass(frozen=True)
class OverlapPlan:
    """Total concurrent early jobs allowed and the thread cap for starting Whisper."""

    proposals: int
    whisper_threads: int


def overlap_plan(threads, available_mib, target_mib, face_lanes, workers_per_lane,
                 speech_active, *, max_proposals=2):
    """Recompute admission from active face lanes and the current speech state.

    Thread counts and lane width must be positive integers. Memory in MiB,
    active lanes and the requested job limit must be nonnegative integers.
    Invalid inputs raise ValueError. Only two speculative passes exist.
    The caller tracks running jobs and measures actual RSS and elapsed time.
    """
    counts = (threads, available_mib, target_mib, face_lanes, workers_per_lane, max_proposals)
    if any(type(n) is not int or n < 0 for n in counts):
        raise ValueError("invalid overlap budget")
    if not threads or not workers_per_lane or type(speech_active) is not bool:
        raise ValueError("invalid worker count or speech state")

    # Leave two threads for native decoders. Give speech up to half the
    # remaining CPU, with at least one thread even on an oversubscribed host.
    workers = face_lanes * workers_per_lane
    compute = threads - 2
    free_threads = compute - workers
    whisper_threads = max(1, min(8, compute // 2, free_threads))

    # Advisory allowances in MiB for the pipeline, face workers and speech.
    # Two passes with six workers model a 4.5 GiB peak, above the ~4 GiB
    # observed in the stream pilot. This estimate cannot enforce an RSS cap.
    free_mib = min(available_mib, target_mib) - 1536 - 128 * workers
    if speech_active:
        free_threads -= whisper_threads
        free_mib -= 1280

    # Budget for one driver plus native work and 512 MiB per early pass.
    slots = min(2, max_proposals, free_threads // 2, free_mib // 512)
    return OverlapPlan(max(0, slots), whisper_threads)
