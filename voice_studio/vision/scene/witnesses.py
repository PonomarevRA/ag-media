"""Select native video frames for a fixed full-frame OCR budget."""

from bisect import bisect_left
from voice_studio.vision.scene_sampling import evenly_spaced


def witness_frames(frames, events, budget):
    """Keep periodic coverage and prefer measured peaks over neighbouring frames.

    Input is a shot-local, source-ordered sequence of (ordinal, milliseconds) pairs.
    Events come from group_events, never from a reference transcript. Return at most
    budget distinct native ordinals. A missing or out-of-shot event costs no slot.
    """
    if type(budget) is not int or budget < 1:
        raise ValueError("Expected a positive OCR budget")
    if not frames:
        return []
    ordinals = [row[0] for row in frames]
    times = [row[1] for row in frames]
    lookup = {key: index for index, key in enumerate(ordinals)}
    if len(lookup) != len(frames) or any(a > b for a, b in zip(times, times[1:])):
        raise ValueError("Expected distinct frames in source-clock order")
    peaks, onsets, edges = [], [], []
    for event in events:
        start = lookup.get(event["onsetFrame"])
        peak = lookup.get(event["peakFrame"])
        if start is None or peak is None or peak < start:
            continue
        if not event.get("transient"):
            continue
        peaks.append(peak)
        onsets.append(start)
        if start:
            edges.append(start - 1)
        after = bisect_left(times, event["eventEndMs"])
        if peak < after < len(times):
            edges.append(after)
    count = min(budget, len(frames))
    if not peaks:
        return evenly_spaced(ordinals, count)
    selected = set(evenly_spaced(range(len(frames)), count // 3))
    for group in (peaks, onsets, edges, evenly_spaced(range(len(frames)), count)):
        candidates = sorted(set(group) - selected)
        selected.update(evenly_spaced(candidates, count - len(selected)))
        if len(selected) == count:
            break
    return [ordinals[index] for index in sorted(selected)]
