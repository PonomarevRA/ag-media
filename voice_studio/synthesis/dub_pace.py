"""Set a conservative articulation rate from text units and measured pauses."""

from array import array
from functools import lru_cache
import json
import sys

import numpy as np

from voice_paths import model_path
from voice_studio.audio.pauses import quiet_spans_samples
from voice_studio.audio.voiced_timing import RATE
from voice_studio.prosody.morpheme_graph import GRAPH_PAUSE_MIN_MS, MORPHEMES, normalized, word_prosody

FRAMES_PER_MS = RATE // 1000
MAX_ACCELERATION = 1.10
# Trial caps for Russian dub dialogue, pending calibration on a larger voice corpus.
MORPHEMES_PER_SECOND = 6.2
SYLLABLES_PER_SECOND = 5.6


@lru_cache(maxsize=1)
def morpheme_counts():
    """Read optional checked counts for inflected forms, with the built-in dictionary as a fallback."""
    known = {word: len(parts) for word, parts in MORPHEMES.items()}
    path = model_path("prosody", "morpheme-counts.json")
    try:
        with path.open(encoding="utf-8") as stream:
            data = json.loads(stream.read(4_000_001))
        if isinstance(data, dict):
            known.update({normalized(word): count for word, count in data.items()
                          if 0 < len(word) <= 64 and type(count) is int and 1 <= count <= len(word)})
    except (OSError, ValueError):
        pass
    return known


def measured_pauses(audio, words):
    """Return leading silence and internal quiet runs corroborated by a word boundary."""
    values = np.rint(audio * 32768).clip(-32768, 32767).astype("<i2")
    samples = array("h", values.tobytes())
    if sys.byteorder != "little":
        samples.byteswap()
    quiet = quiet_spans_samples(samples, RATE, GRAPH_PAUSE_MIN_MS, include_edges=True)
    junctions = [(left[3], right[2]) for left, right in zip(words, words[1:])]
    pauses = []
    for span in quiet:
        start, end = (round(span[key] * RATE) for key in ("start", "end"))
        if start == 0 or len(audio) - end <= FRAMES_PER_MS:
            pauses.append((start, min(end, len(audio)), False))
            continue
        center = (start + end) / (2 * FRAMES_PER_MS)
        if any(left - 120 <= center <= right + 120 for left, right in junctions):
            pauses.append((start, end, True))
    return pauses


def articulation_plan(audio, words, *, counts=None):
    """Choose speed from spoken units per second, without charging the rate for pauses."""
    pauses = measured_pauses(audio, words)
    frames = len(audio) - sum(end - start for start, end, _ in pauses)
    dictionary = morpheme_counts() if counts is None else counts
    matched = [dictionary.get(normalized(word[0])) for word in words]
    syllables = sum(len(word_prosody(word[0], None)[0]) for word in words)
    morphs = sum(matched) if matched and all(matched) else None
    seconds = frames / RATE
    speed = 1.
    if syllables and seconds > .4:
        speed = min(MAX_ACCELERATION, SYLLABLES_PER_SECOND * seconds / syllables)
        if morphs is not None:
            speed = min(speed, MORPHEMES_PER_SECOND * seconds / morphs)
        speed = max(1., round(speed, 3))
    internal = [(start, end) for start, end, internal in pauses if internal]
    report = {
        "morphemeCount": morphs, "morphemeWordCoverage": sum(count is not None for count in matched),
        "wordCount": len(words), "syllableCount": syllables,
        "articulationMs": round(frames / FRAMES_PER_MS, 1), "pauseCount": len(internal),
        "pauseMs": round(sum(end - start for start, end in internal) / FRAMES_PER_MS, 1),
        "morphemesPerSecond": round(morphs / seconds, 2) if morphs is not None and seconds > 0 else None,
        "syllablesPerSecond": round(syllables / seconds, 2) if seconds > 0 else None,
    }
    return speed, [(start, end) for start, end, _ in pauses], report
