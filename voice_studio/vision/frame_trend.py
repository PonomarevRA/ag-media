"""Maintain a spatial trend while successive bands still corroborate it."""


def confirmed_prefix(observations):
    """Allow one missing band, ending at the last hit before two consecutive misses."""
    last = -1
    hits = misses = 0
    for index, observed in enumerate(observations):
        if observed:
            last = index
            hits += 1
            misses = 0
        else:
            misses += 1
            if misses == 2:
                break
    return last + 1, hits
