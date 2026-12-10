"""Match timed words and known roots across two independently measured speech clocks."""

from dataclasses import dataclass
import re
import unicodedata

from voice_studio.prosody.morpheme_graph import MORPHEMES, TOKEN, normalized

MAX_UNITS = 96
KANA = re.compile(r"[ァ-ヺー]+")
CYRILLIC = re.compile(r"[а-яё]+")
LATIN = re.compile(r"[a-z]+")
# Separate katakana names from the rest of a Japanese transcript without guessing kanji readings.
JAPANESE_PARTS = re.compile(r"[ァ-ヺー]+|[一-鿿々]+|[ぁ-ゖ]+|[a-zA-Z0-9]+")
KANA_GROUPS = (
    ("アイウエオ", "a i u e o"), ("カキクケコ", "ka ki ku ke ko"),
    ("ガギグゲゴ", "ga gi gu ge go"), ("サシスセソ", "sa shi su se so"),
    ("ザジズゼゾ", "za ji zu ze zo"), ("タチツテト", "ta chi tsu te to"),
    ("ダヂヅデド", "da ji zu de do"), ("ナニヌネノ", "na ni nu ne no"),
    ("ハヒフヘホ", "ha hi fu he ho"), ("バビブベボ", "ba bi bu be bo"),
    ("パピプペポ", "pa pi pu pe po"), ("マミムメモ", "ma mi mu me mo"),
    ("ヤユヨ", "ya yu yo"), ("ラリルレロ", "ra ri ru re ro"),
    ("ワヲン", "wa o n"), ("ヴ", "vu"),
)
KANA_SOUNDS = {char: sound for chars, row in KANA_GROUPS for char, sound in zip(chars, row.split(), strict=True)}
SOFT_KANA = {"キ": "ky", "ギ": "gy", "シ": "sh", "ジ": "j", "チ": "ch",
             "ニ": "ny", "ヒ": "hy", "ビ": "by", "ピ": "py", "ミ": "my", "リ": "ry"}
CYRILLIC_SOUNDS = dict(zip(
    "абвгдежзийклмнопрстуфхцчшщъыьэюяё",
    "a b v g d e zh z i i k l m n o p r s t u f h ts ch sh shch _ y _ e yu ya yo".split(),
    strict=True,
))
FUNCTION_WORDS = frozenset("the and you was for are but its that with this have from not это для что как или она они его был так уже ещё вот кто".split())


@dataclass(frozen=True)
class SpeechUnit:
    """A word or recognized token with an interval in local clip milliseconds."""

    text: str
    start_ms: int
    end_ms: int

    def report(self):
        """List known morphology separately from the measured enclosing interval."""
        return {"text": self.text, "startMs": self.start_ms, "endMs": self.end_ms,
                "morphemes": [{"text": part, "role": role}
                              for part, role in MORPHEMES.get(normalized(self.text), ())]}


def script_units(text, language):
    """Read script tokens for a cheap preflight or same-side ASR verification."""
    pattern = JAPANESE_PARTS if language == "ja" else TOKEN
    return pattern.findall(unicodedata.normalize("NFKC", text))


def _kana_sound(text):
    """Read common katakana spellings of loanwords, abstaining on unknown combinations."""
    parts = []
    index = 0
    while index < len(text):
        char = text[index]
        nxt = text[index + 1:index + 2]
        if char in SOFT_KANA and nxt in ("ャ", "ュ", "ョ"):
            parts.append(SOFT_KANA[char] + {"ャ": "a", "ュ": "u", "ョ": "o"}[nxt])
            index += 2
            continue
        if char != "ー":
            if char not in KANA_SOUNDS:
                return ""
            parts.append(KANA_SOUNDS[char])
        index += 1
    return "".join(parts)


def phonetic_key(text):
    """Get a conservative cross-script spelling key for shared names and loanwords."""
    base = unicodedata.normalize("NFKC", text).replace("\u0301", "").casefold()
    if KANA.fullmatch(base):
        spelling = _kana_sound(base)
    elif CYRILLIC.fullmatch(base):
        spelling = "".join(CYRILLIC_SOUNDS[char] for char in base).replace("_", "")
    elif LATIN.fullmatch(base):
        spelling = base
    else:
        return ""
    return re.sub(r"([aeiou])\1+", r"\1", spelling)


def cell(left, right):
    """Score only evidenced intersections and describe the matched string."""
    first, second = normalized(left), normalized(right)
    if first in FUNCTION_WORDS or second in FUNCTION_WORDS:
        return None
    if first == second and len(first) >= 3 and first.isalpha():
        return 1., "exact", first
    a = {part for part, role in MORPHEMES.get(first, ()) if role == "корень"}
    b = {part for part, role in MORPHEMES.get(second, ()) if role == "корень"}
    if a & b:
        return .92, "shared-root", min(a & b)
    key = phonetic_key(left)
    if len(key) >= 5 and key == phonetic_key(right):
        return .95, "phonetic-spelling", key
    return None


def _in_script(token, script):
    """Check provided text without treating a common vowel as a spelling match."""
    if not script or normalized(token) in script:
        return True
    key = phonetic_key(token)
    return len(key) >= 5 and any(phonetic_key(word) == key for word in script)


def _japanese_ranges(row, script):
    """Locate script-compatible substrings on actual Whisper token boundaries."""
    pieces, boundaries = [], {}
    cursor = 0
    for token in row.get("tokens", ()):
        spoken = token.get("text", "")
        if not spoken or spoken.startswith("[_"):
            continue
        offsets = token.get("offsets", {})
        start, end = offsets.get("from"), offsets.get("to")
        if type(start) is not int or type(end) is not int or start > end:
            return []
        pieces.append(spoken)
        boundaries[cursor] = start
        cursor += len(spoken)
        boundaries[cursor] = end
    joined = "".join(pieces)
    if not joined:
        return []
    spans = set()
    for part in JAPANESE_PARTS.finditer(joined):
        spans.add(part.span())
        if KANA.fullmatch(part.group()) and script:
            # ASR may join neighboring names into one katakana run.
            cuts = sorted(i for i in boundaries if part.start() <= i <= part.end())
            for i, start in enumerate(cuts):
                for end in cuts[i+1:i+12]:
                    if _in_script(joined[start:end], script):
                        spans.add((start, end))
    result = []
    for start, end in sorted(spans, key=lambda span: (span[0], -span[1])):
        token = joined[start:end]
        if start in boundaries and end in boundaries and _in_script(token, script):
            result.append((token, boundaries[start], boundaries[end]))
    return result


def timed_units(segments, text, language, duration_ms):
    """Take non-overlapping ASR tokens with approximate measured boundaries."""
    script = {normalized(word) for word in script_units(text, language)[:MAX_UNITS]}
    result = []
    previous = 0
    for row in segments:
        offsets = row.get("offsets", {})
        start, end = offsets.get("from"), offsets.get("to")
        ranges = _japanese_ranges(row, script) if language == "ja" else []
        if not ranges:
            tokens = script_units(row.get("text", ""), language)
            if len(tokens) == 1 and type(start) is int and type(end) is int and _in_script(tokens[0], script):
                ranges = [(tokens[0], start, end)]
        for token, start, end in ranges:
            if end > duration_ms + 20:
                continue
            end = min(end, duration_ms)
            if not previous <= start < end or not 60 <= end - start <= 1200:
                continue
            result.append(SpeechUnit(token, start, end))
            previous = end
            if len(result) == MAX_UNITS:
                return result
    return result


def compare_units(source, dubbed, meaning_pairs=frozenset()):
    """Return a sparse matrix and mutual unambiguous matches, allowing reordered words."""
    rows, columns = [[] for _ in source], [[] for _ in dubbed]
    cells = []
    for i, first in enumerate(source):
        for j, second in enumerate(dubbed):
            match = cell(first.text, second.text)
            if match is None and (normalized(first.text), normalized(second.text)) in meaning_pairs:
                match = .90, "translated-both-ways", first.text
            if match:
                score, basis, label = match
                item = {"row": i, "column": j, "score": score, "basis": basis, "label": label}
                cells.append(item)
                rows[i].append(item)
                columns[j].append(item)

    def unique_best(items):
        """Abstain when the next candidate is within eight hundredths of the best one."""
        ranked = sorted(items, key=lambda item: -item["score"])
        if ranked and (len(ranked) == 1 or round(ranked[0]["score"] - ranked[1]["score"], 4) >= .08):
            return ranked[0]
        return None

    column_best = [unique_best(items) for items in columns]
    anchors = []
    for items in rows:
        best = unique_best(items)
        if best is not None and column_best[best["column"]] is best:
            anchors.append(best)
    anchors.sort(key=lambda item: item["column"])
    return {"rows": [unit.report() for unit in source], "columns": [unit.report() for unit in dubbed],
            "cells": cells, "anchors": anchors}


def validate_block_plan(value):
    """Validate an original-order pair of block arrays and a zero-based dub permutation."""
    if not isinstance(value, dict):
        raise ValueError("Нужны исходные блоки, их переводы и порядок озвучки.")
    source, translated, order = (value.get(key) for key in ("sourceBlocks", "translatedBlocks", "spokenOrder"))
    if not isinstance(source, list) or not isinstance(translated, list) or not 1 <= len(source) == len(translated) <= 24:
        raise ValueError("Нужно от 1 до 24 пар исходных и переведённых блоков.")
    for blocks in (source, translated):
        if any(not isinstance(text, str) or not 1 <= len(text.strip()) <= 300 for text in blocks):
            raise ValueError("Каждый блок должен содержать от 1 до 300 символов.")
    if order is None:
        order = list(range(len(source)))
    if (not isinstance(order, list) or any(type(index) is not int for index in order)
            or sorted(order) != list(range(len(source)))):
        raise ValueError("Порядок озвучки должен перечислить все индексы блоков от нуля, каждый ровно один раз.")
    return {"sourceBlocks": source, "translatedBlocks": translated, "spokenOrder": order}


def _locate_blocks(blocks, indices, heard, language):
    """Attach unique contiguous ASR matches in speaking order to stable block IDs."""
    actual = [normalized(unit.text) for unit in heard]
    found = []
    previous = 0
    for block_id in indices:
        text = blocks[block_id]
        expected = [normalized(part) for part in script_units(text, language)]
        size = len(expected)
        if not size:
            continue
        candidates = [i for i in range(previous, len(actual) - size + 1) if actual[i:i+size] == expected]
        if len(candidates) != 1:
            continue
        begin = candidates[0]
        previous = begin + size
        found.append((block_id, SpeechUnit(text, heard[begin].start_ms, heard[previous - 1].end_ms)))
    return found


def compare_blocks(source, dubbed, plan, source_language, dub_language):
    """Find spoken spans independently and connect them using submitted block identities."""
    original = _locate_blocks(plan["sourceBlocks"], range(len(plan["sourceBlocks"])), source, source_language)
    translated = _locate_blocks(plan["translatedBlocks"], plan["spokenOrder"], dubbed, dub_language)
    positions = {index: row for row, (index, _) in enumerate(original)}
    cells = []
    for column, (index, _) in enumerate(translated):
        if index in positions:
            cells.append({"row": positions[index], "column": column, "score": 1., "basis": "provided-block-order",
                          "label": str(index), "blockId": index})
    return {"rows": [unit.report() | {"blockId": index} for index, unit in original],
            "columns": [unit.report() | {"blockId": index} for index, unit in translated],
            "cells": cells, "anchors": cells, "spokenOrder": plan["spokenOrder"]}
