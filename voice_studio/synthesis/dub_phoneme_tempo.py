"""Estimate Russian vowel boundaries and soften excessive length in a dry dub."""

from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
import unicodedata
import wave

import numpy as np

from voice_studio.audio.voiced_timing import RATE, shorten, sustained_runs
from voice_studio.prosody.prosody import lexical_stress
from voice_studio.prosody.stress import ACUTE, VOWELS, resources
from voice_studio.synthesis.dub_dynamic_tempo import kept_tempo, shorten_lead_in
from voice_studio.synthesis.dub_timing import DYNAMIC_TEMPO_MIN_MS

WORD = re.compile(r"[а-яё\u0301]+")
HARD_END = re.compile(r"[.!?…]")
FRAMES_PER_MS = RATE // 1000
MAX_CUE_FRAMES = 24 * RATE
FILTER_TICKS = np.arange(-24, 25)
LOW_PASS = np.sinc(FILTER_TICKS * (14000 / RATE)) * np.hanning(len(FILTER_TICKS))
LOW_PASS /= LOW_PASS.sum()


@dataclass(frozen=True)
class Vowel:
    """One acoustically measured vowel core with a matched Russian vowel letter."""

    word: str
    letter: str
    stressed: bool
    region: tuple


def aligned_words(text, recognized, duration_ms):
    """Pair exact Russian words with monotonic ASR windows; accept ё/е variation."""
    if any((c.isalnum() and not WORD.fullmatch(c)) for c in text):
        return []
    script = list(WORD.finditer(text))
    if len(script) != len(recognized):
        return []
    result = []
    previous = 0
    for index, (token, row) in enumerate(zip(script, recognized, strict=True)):
        marked = token.group()
        word = marked.replace(ACUTE, "")
        decoded = WORD.findall(row["text"].casefold())
        if len(decoded) != 1 or decoded[0].replace("ё", "е") != word.replace("ё", "е"):
            return []
        start, end = (row["offsets"][key] for key in ("from", "to"))
        if type(start) is not int or type(end) is not int or not previous <= start < end <= duration_ms:
            return []
        previous = end
        next_boundary = script[index + 1].start() if index + 1 < len(script) else len(text)
        final = index == len(script) - 1 or bool(HARD_END.search(text[token.end():next_boundary]))
        result.append((word, marked, start, end, final, token.span()))
    return result


def stress_index(text, word, marked, span):
    """Use explicit marks, ё and the existing lexical stress rules; abstain if unknown."""
    if ACUTE in marked:
        position = marked.index(ACUTE) - 1
        return position if marked.count(ACUTE) == 1 and 0 <= position < len(word) and word[position] in VOWELS else None
    vowels = [index for index, char in enumerate(word) if char in VOWELS]
    if len(vowels) == 1:
        return vowels[0]
    start, end = span
    index, _ = lexical_stress(word, text[max(0, start - 45):start], text[end:end + 45],
                              resources(), experimental=False)
    return index


def vowel_boundaries(text, words, runs):
    """Resolve vowel order only when the word has one distinct core per written vowel."""
    result = []
    for index, (word, marked, start, end, final, span) in enumerate(words):
        if final:
            continue
        stress = stress_index(text, word, marked, span)
        if stress is None:
            continue
        letters = [(position, char) for position, char in enumerate(word) if char in VOWELS]
        # The RNNT frame is an emission anchor, so a gap may contain the tail of the vowel.
        previous_end = words[index - 1][3] if index else 0
        reserved_tail = min(start, previous_end + 80) if index else 0
        left = max(reserved_tail, start - 35) * FRAMES_PER_MS
        right = min(words[index + 1][2], end + 80) * FRAMES_PER_MS
        regions = [run for run in runs if left <= (run[0] + run[1]) / 2 < right]
        if len(regions) != len(letters):
            continue
        for (position, letter), run in zip(letters, regions, strict=True):
            begin, finish, pitch = run
            lower, upper = max(left, begin), min(right, finish)
            if upper - lower >= (finish - begin) * .85:
                result.append(Vowel(word, letter, position == stress, (lower, upper, pitch)))
    return result


def shorten_dialogue_cue(audio, text, recognize_words):
    """Shorten up to two verified overlong vowels, retaining a stricter stressed limit."""
    if not RATE // 2 <= len(audio) <= MAX_CUE_FRAMES:
        return audio, []
    runs = sustained_runs(audio)
    if len(runs) < 5:
        return audio, []
    baseline = np.median([end - start for start, end, _ in runs])
    minimum = max(185 * FRAMES_PER_MS, round(baseline * 1.55))
    if not any(end - start >= minimum for start, end, _ in runs[:-1]):
        return audio, []
    text = unicodedata.normalize("NFC", text.casefold())
    words = aligned_words(text, recognize_words(audio), len(audio) // FRAMES_PER_MS)
    candidates = []
    for vowel in vowel_boundaries(text, words, runs):
        start, end, _ = vowel.region
        if end - start >= (max(minimum, 210 * FRAMES_PER_MS) if vowel.stressed else minimum):
            candidates.append(vowel)
    candidates.sort(key=lambda vowel: vowel.region[1] - vowel.region[0], reverse=True)
    chosen = sorted(candidates[:2], key=lambda vowel: vowel.region[0])
    corrected, edits = shorten(audio, [(vowel.region, .08 if vowel.stressed else .17) for vowel in chosen])
    if not edits or not aligned_words(text, recognize_words(corrected), len(corrected) // FRAMES_PER_MS):
        return audio, []
    mapped = {vowel.region[0]: vowel for vowel in chosen}
    details = []
    for edit in edits:
        vowel = mapped[edit.region_start]
        details.append({
            "word": vowel.word, "vowelLetter": vowel.letter, "stressed": vowel.stressed,
            "startMs": round(edit.region_start / FRAMES_PER_MS, 2),
            "endMs": round(edit.region_end / FRAMES_PER_MS, 2),
            "removedFrames": edit.shift,
            "pitchBeforeHz": round(edit.pitch_before_hz, 1), "pitchAfterHz": round(edit.pitch_after_hz, 1),
        })
    return corrected, details


def shorten_phrase_cue(audio, text, recognize_words):
    """Use recognized words as a guard before and after changing a long cue's tempo."""
    duration = len(audio) // FRAMES_PER_MS
    if not DYNAMIC_TEMPO_MIN_MS <= duration <= MAX_CUE_FRAMES // FRAMES_PER_MS:
        return audio, []
    text = unicodedata.normalize("NFC", text.casefold())
    words = aligned_words(text, recognize_words(audio), duration)
    candidate, tempo = shorten_lead_in(audio, text, words)
    if tempo is None:
        return audio, []
    if tempo["removedFrames"] and not aligned_words(text, recognize_words(candidate), len(candidate) // FRAMES_PER_MS):
        return audio, [kept_tempo(tempo, "recognition-check")]
    return candidate, [tempo]


def recognize_with(model, audio):
    """Prepare anti-aliased 16 kHz audio and return word windows on the input clock."""
    from voice_studio.speech.gigaam_worker import timed_words
    filtered = np.convolve(audio, LOW_PASS, mode="same")
    indices = np.arange(0, len(audio) - 1, 1.5)
    signal = np.interp(indices, np.arange(len(audio)), filtered).astype(np.float32)
    duration_ms = len(audio) // FRAMES_PER_MS
    return timed_words(model.decode(signal), 0, 0, duration_ms)


def render_spans(source, destination, cues, recognize_words, *, phrase_tempo=False):
    """Preserve the dialogue sample clock, padding only the time reclaimed inside each cue."""
    process_cue = shorten_phrase_cue if phrase_tempo else shorten_dialogue_cue
    reports = []
    with wave.open(str(source), "rb") as dry, wave.open(str(destination), "wb") as output:
        if (dry.getframerate(), dry.getnchannels(), dry.getsampwidth()) != (RATE, 1, 2):
            raise ValueError("Local tempo requires mono PCM16 at 24 kHz")
        output.setparams(dry.getparams())
        for cue in cues:
            start = cue["start"]
            stop = min(cue["stop"], dry.getnframes())
            if not dry.tell() <= start < stop:
                continue
            output.writeframesraw(dry.readframes(start - dry.tell()))
            pcm = dry.readframes(stop - start)
            audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
            changed, edits = process_cue(audio, cue["text"], recognize_words)
            if edits:
                removed = len(audio) - len(changed)
                if removed:
                    pcm = np.rint(changed * 32768).clip(-32768, 32767).astype("<i2").tobytes() + bytes(removed * 2)
                reports.append({"index": cue["index"], "removedFrames": removed, "edits": edits})
            output.writeframesraw(pcm)
        output.writeframesraw(dry.readframes(dry.getnframes() - dry.tell()))
    return reports


def main():
    """Run the locally installed Russian recognizer once for all eligible cues."""
    from voice_studio.speech.gigaam_worker import Decoder, ort

    source, destination, plan, encoder, advance, vocabulary, mode = sys.argv[1:]
    ort.disable_telemetry_events()
    model = Decoder(encoder, advance, vocabulary, 2)
    cues = json.loads(Path(plan).read_text(encoding="utf-8"))
    result = render_spans(source, destination, cues, lambda audio: recognize_with(model, audio),
                          phrase_tempo=mode == "phrases")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
