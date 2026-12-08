"""Rank TTS references by signal quality within independently matched voices."""

from itertools import combinations
from statistics import median

from voice_studio.prosody.reference_script import spoken_words

# Retain the existing dubbing acceptance threshold. Cosine is an encoder score.
MIN_AGREEMENT = .70


def reference_quality(signal):
    """Score useful active length, level, headroom and separation from quiet frames."""
    active, duration = signal["activeMs"], signal["durationMs"]
    level = signal["speechDbfs"]
    length = min(active / 2400, 1.)
    occupancy = min(active / max(duration, 1) / .68, 1.)
    clarity = min(max(0., level - signal["quietDbfs"]) / 24, 1.)
    if active >= duration * .92:
        # A continuously voiced sample offers no independent background measurement.
        clarity = .5
    headroom = max(0., 1 - abs(level + 21) / 24)
    clipping = min(1., signal["clippedFraction"] / .001)
    return round(.27 * length + .22 * occupancy + .20 * clarity + .20 * headroom
                 + .11 * (1 - clipping), 4)


def transcript_coverage(text):
    """Use unique letter trigrams as a cheap variety tie-breaker, independent of ASR."""
    words = spoken_words(text)
    return {word[index:index + 3] for word in words for index in range(len(word) - 2)}


def prompt_score(row):
    """Combine bounded signal quality with a neutral-take preference."""
    return row.get("qualityScore", 0.) + (.10 if row.get("prompt") in {"neutral-a", "neutral-b"} else 0.)


def consistent_group(rows, similarities):
    """Find the largest mutually consistent set without transitive speaker merges."""
    keys = sorted({index for pair in similarities for index in pair})
    for size in range(len(keys), 1, -1):
        options = []
        for cluster in combinations(keys, size):
            scores = [similarities.get(pair, -1.) for pair in combinations(cluster, 2)]
            if min(scores) >= MIN_AGREEMENT:
                options.append((cluster, median(scores), median(prompt_score(rows[index]) for index in cluster)))
        if options:
            # If two equally large groups disagree, require an additional member to resolve them.
            if size * 2 <= len(keys) and any(set(a[0]).isdisjoint(b[0]) for a, b in combinations(options, 2)):
                return ()
            return max(options, key=lambda item: (item[1] + .15 * item[2], item[1]))[0]
    return ()


def order_references(rows, cluster, similarities, texts):
    """Start from a clean representative, then prefer diverse supporting transcripts."""
    peers = {}
    for index in cluster:
        peers[index] = median(similarities[tuple(sorted((index, other)))] for other in cluster if index != other)
    ranked = sorted(cluster, key=lambda i: (-round(peers[i] + .20 * prompt_score(rows[i]), 6), i))
    if not ranked:
        return []
    first = ranked.pop(0)
    covered = transcript_coverage(texts[first])
    ranked.sort(key=lambda i: (-(.65 * peers[i] + .25 * prompt_score(rows[i])
                                 + .10 * min(1., len(transcript_coverage(texts[i]) - covered) / 24)), i))
    return [first, *ranked]
