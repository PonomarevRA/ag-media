"""Spend a small optional sampling budget on changes between existing anchors."""

from bisect import bisect_right
from heapq import nlargest
import os

from voice_studio import inference_pilot


def want_peaks():
    """Only opt-in pilots may expand the visual evidence timeline."""
    return inference_pilot.enabled() and os.getenv("AG_MEDIA_ADAPTIVE_FRAMES") == "peaks"


def candidates(scores, frames, cuts, observed):
    """Keep the leading edge of a short change, ignoring sustained motion and shot edges."""
    for index in range(2, len(scores) - 1):
        if index in cuts or index - 1 in cuts or index + 1 in cuts:
            continue
        ordinal, stamp = frames[index]
        value = scores[index]
        if ordinal in observed or value < 0.012 or value <= scores[index - 1]:
            continue
        # Do not suppress a one-frame flash whose return edge is even stronger.
        background = max(scores[index - 2], scores[index - 1])
        if value > 3 * background:
            yield value - background, index, stamp


def augment_peaks(plan, frames, cuts, scores):
    """Add at most eight native samples, keeping all original anchors and final cuts."""
    if not scores or len(scores) != len(frames) or not plan:
        return
    budget = min(8, 1 + (len(plan) - 1) // 20)
    boundaries = sorted(i for i in cuts if 0 < i < len(frames))
    observed = {row["sourceFrame"] for row in plan}
    chosen = []
    ranked = nlargest(8 * budget, candidates(scores, frames, cuts, observed))
    for _, index, stamp in ranked:
        if any(abs(stamp - other) < 250 for other in chosen):
            continue
        chosen.append(stamp)
        plan.append(dict(sourceFrame=frames[index][0], timeMs=stamp, shot=bisect_right(boundaries, index),
                         objects=True, ocr=True, peak=True, anchor=False, sectors=False, phase=None))
        if len(chosen) == budget:
            break
    if chosen:
        plan.sort(key=lambda row: row["sourceFrame"])
    inference_pilot.event("scene_peaks", budget=budget, added=len(chosen))
