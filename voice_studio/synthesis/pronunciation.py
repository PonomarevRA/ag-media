"""Literal, opt-in respellings shared by preview, synthesis and video dubbing."""

import re
from unicodedata import normalize

from voice_studio.synthesis.russian_numbers import normalize_russian_numbers

INVALID = "Укажи уникальные выражения до 64 символов и варианты произношения до 100 символов."
TOO_LONG = "После замены текст озвучки слишком длинный. Сократи фразу или правила."
# Match protected spans before any term, including an acronym inside an address.
PROTECTED = (r"\x60[^\x60]*(?:\x60|$)|(?i:https?://|www\.)\S+|"
             r"[\w.+-]+@[\w.-]+\.\w+|\w+(?:\.\w+)+|(?:[/\\][\w.-]+)+")


def _literal(value, limit):
    """Reject controls, empty spellings and punctuation-only rules."""
    if not isinstance(value, str) or not value.isprintable():
        raise ValueError(INVALID)
    value = normalize("NFC", value.strip())
    if not 1 <= len(value) <= limit or not any(c.isalnum() for c in value):
        raise ValueError(INVALID)
    return value


class Pronunciation:
    """Compile the selected language's rules once for an entire set of takes or cues."""

    def __init__(self, rules):
        """Validate all entries before submitting any work. Terms are case-sensitive."""
        if not isinstance(rules, list) or len(rules) > 50:
            raise ValueError("Проверь словарь произношения. Допустимо до 50 правил.")
        self.entries = {}
        self.pattern = None
        for rule in rules:
            if not isinstance(rule, dict) or set(rule) != {"from", "to"}:
                raise ValueError(INVALID)
            term = _literal(rule["from"], 64)
            if term in self.entries:
                raise ValueError(INVALID)
            self.entries[term] = _literal(rule["to"], 100)
        if self.entries:
            terms = sorted(self.entries, key=len, reverse=True)
            choices = "|".join(re.escape(term) for term in terms)
            self.pattern = re.compile(PROTECTED + r"|(?<![\w\u0300-\u036f])(?P<term>" + choices
                                      + r")(?![\w\u0300-\u036f])")

    def apply(self, text, limit, *, matched=None):
        """Replace the longest whole term once, never feeding a replacement into another rule."""
        if self.pattern is None:
            return text, 0
        matches = 0

        def replace(match):
            """Leave protected spans alone and treat even backslashes as literal output."""
            nonlocal matches
            term = match["term"]
            if term is None:
                return match[0]
            matches += 1
            if matched is not None:
                matched[term] = self.entries[term]
            return self.entries[term]

        result = self.pattern.sub(replace, normalize("NFC", text))
        if not matches:
            return text, 0
        if limit is not None and len(result) > limit:
            raise ValueError(TOO_LONG)
        return result, matches

    def recognized(self, transcript):
        """Expand only abbreviations used on this take when ASR writes the short form."""
        return self.apply(transcript, None)[0]


def prepare_reading(text, language, rules):
    """Keep the original transcript out of model input and limit scoring aliases to this take."""
    if not isinstance(text, str) or not 1 <= len(text.strip()) <= 500:
        raise ValueError("Введите текст длиной от 1 до 500 символов.")
    used = {}
    spoken, matches = Pronunciation(rules).apply(text.strip(), 500, matched=used)
    if language == "ru":
        spoken = normalize_russian_numbers(spoken)
    if len(spoken) > 500:
        raise ValueError(TOO_LONG)
    # A dictated acronym can return as one token. Never excuse unrelated substitutions.
    aliases = [{"from": key, "to": value} for key, value in used.items()
               if key.isalpha() and key.isupper() and len(key) >= 2 and len(value.split()) > 1]
    return {"spokenText": spoken, "matches": matches}, Pronunciation(aliases) if aliases else None


def preview(text, language, rules):
    """Return the baseline speech input without an engine call or a write to the corpus."""
    return prepare_reading(text, language, rules)[0]
