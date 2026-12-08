"""Select native frame ordinals and keep the source decode clock consistent."""

SCROLL_SAMPLE_MS = 65


def scene_source_inputs(source, formats, window=None):
    """Build identical source decode options for the early scan and normal scene stage."""
    inputs = ["-protocol_whitelist", "file,pipe", "-format_whitelist", formats]
    if window is not None:
        start, end = window
        inputs.extend(["-ss", f"{start / 1000:.3f}", "-t", f"{(end - start) / 1000:.3f}"])
    return [*inputs, "-i", str(source)]


def frame_selection(plan):
    """Encode adjacent arithmetic runs compactly for FFmpeg's source-frame selector."""
    indices = [row["sourceFrame"] for row in plan]
    terms = []
    start = 0
    while start < len(indices):
        first = indices[start]
        if start + 1 == len(indices):
            terms.append(f"eq(n\\,{first})")
            break
        stride = indices[start + 1] - first
        end = start + 1
        while end + 1 < len(indices) and indices[end + 1] - indices[end] == stride:
            end += 1
        band = f"between(n\\,{first}\\,{indices[end]})"
        if stride > 1:
            band += f"*not(mod(n-{first}\\,{stride}))"
        terms.append(band)
        start = end + 1
    return "+".join(terms)


def scroll_clock(frames, cuts):
    """Keep native frame ordinals for a potential high-rate UI pass within each shot."""
    clock = []
    shot, previous = -1, float("-inf")
    for index, (source_frame, stamp) in enumerate(frames):
        if index == 0 or index in cuts:
            shot += 1
            previous = float("-inf")
        if stamp - previous >= SCROLL_SAMPLE_MS:
            clock.append((shot, stamp, source_frame))
            previous = stamp
    return clock
