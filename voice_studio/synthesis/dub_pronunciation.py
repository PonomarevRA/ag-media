"""Prepare a narrow technical pronunciation variant for the dub engine."""

import re


RUSSIAN_TECHNICAL_INITIALISMS = {
    "API": "эй пи ай",
    "GPU": "джи пи ю",
    "OCR": "оу си ар",
    "SDK": "эс ди кей",
    "SRT": "эс ар ти",
    "TTS": "ти ти эс",
}

# Require a standalone token. A dot inside a filename or namespace is not a boundary.
INITIALISM = re.compile(r"(?<![^\s(«“\[])[A-Z]{3}(?=[!?.,;:…]?(?:$|[\s)»”\]]))")
VERBATIM = re.compile(r"`[^`]*(?:`|$)")


def expand_technical_initialisms(text, language):
    """Spell selected uppercase technical abbreviations and preserve inline code."""
    if language not in {"ru", "en"}:
        return text

    def expand(match):
        """Use only terms with a conventional reading in a technical context."""
        token = match.group()
        russian = RUSSIAN_TECHNICAL_INITIALISMS.get(token)
        if russian is None:
            return token
        return russian if language == "ru" else " ".join(token)

    parts = []
    cursor = 0
    for verbatim in VERBATIM.finditer(text):
        parts.append(INITIALISM.sub(expand, text[cursor:verbatim.start()]))
        parts.append(verbatim.group())
        cursor = verbatim.end()
    parts.append(INITIALISM.sub(expand, text[cursor:]))
    return "".join(parts)
