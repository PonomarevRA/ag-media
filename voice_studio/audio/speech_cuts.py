"""Plan excerpts that retain whole source and dubbed dialogue on a common clock."""

from bisect import bisect_right

PHRASE_GUARD_MS = 100
MEASURED_LEAD_MS = 40
PAUSE_MARGIN_MS = 30


def merge_ranges(ranges):
    """Return the ordered union of half-open millisecond intervals."""
    merged = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1]:
            start_before, end_before = merged[-1]
            merged[-1] = (start_before, max(end_before, end))
        else:
            merged.append((start, end))
    return merged


def protected_speech(cues, duration_ms, lead_ms):
    """Protect both the transcript timing and actual speech timing around each cue."""
    protected = []
    for cue in cues:
        starts = [cue["startMs"]]
        ends = [cue["endMs"]]
        for start_key, end_key in (
            ("sourceSpeechStartMs", "sourceSpeechEndMs"),
            ("renderedStartMs", "renderedEndMs"),
        ):
            start, end = cue.get(start_key), cue.get(end_key)
            if type(start) is int and type(end) is int and 0 <= start < end <= duration_ms:
                starts.append(start)
                ends.append(end)
        protected.append((max(0, min(starts) - lead_ms),
                          min(duration_ms, max(ends) + PHRASE_GUARD_MS)))
    return merge_ranges(protected)


def quiet_cut_ranges(source_pauses, dub_pauses):
    """Find intervals quiet on both tracks, leaving space before and after a cut."""
    source, dub = merge_ranges(source_pauses), merge_ranges(dub_pauses)
    left = right = 0
    while left < len(source) and right < len(dub):
        source_start, source_end = source[left]
        dub_start, dub_end = dub[right]
        start = max(source_start, dub_start) + PAUSE_MARGIN_MS
        end = min(source_end, dub_end) - PAUSE_MARGIN_MS
        if start <= end:
            yield start, end
        if source_end <= dub_end:
            left += 1
        if dub_end <= source_end:
            right += 1


def inter_phrase_pauses(quiet, protected):
    """Discard silence inside cues, including natural pauses between their words."""
    ends = [end for _, end in protected]
    for left, right in quiet:
        first = bisect_right(ends, left)
        for index in range(first, len(protected)):
            start, end = protected[index]
            if start > right:
                break
            if left <= start:
                yield left, start
            left = end
            if left > right:
                break
        if left <= right:
            yield left, right


def semantic_boundary(stamp, protected, *, opening):
    """Use guarded cue edges when only transcript timing is available."""
    for start, end in protected:
        if stamp <= start:
            break
        if stamp < end:
            return start if opening else end
    return stamp


def plan_excerpts(requests, cues, duration_ms, *, source_pauses=None, dub_pauses=None):
    """Expand to common pauses or file edges. Without measurements, use guarded cue edges."""
    measured = source_pauses is not None and dub_pauses is not None
    lead_ms = MEASURED_LEAD_MS if measured else PHRASE_GUARD_MS
    protected = protected_speech(cues, duration_ms, lead_ms)
    pauses = None
    if measured:
        quiet = quiet_cut_ranges(source_pauses, dub_pauses)
        pauses = list(inter_phrase_pauses(quiet, protected))
    expanded = []
    for start, end in requests:
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= duration_ms:
            raise ValueError("Excerpt boundaries must be ordered milliseconds within the source.")
        if pauses is None:
            safe_start = semantic_boundary(start, protected, opening=True)
            safe_end = semantic_boundary(end, protected, opening=False)
        else:
            safe_start = max((min(right, start) for left, right in pauses if left <= start), default=0)
            safe_end = min((max(left, end) for left, right in pauses if end <= right), default=duration_ms)
        expanded.append((safe_start, safe_end))
    return merge_ranges(expanded)
