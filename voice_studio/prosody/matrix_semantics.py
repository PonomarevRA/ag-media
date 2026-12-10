"""Verify candidate cross-language correspondences with installed local translation assets."""

from voice_studio.prosody.anchor_matrix import FUNCTION_WORDS, normalized
from voice_studio.synthesis.apple_translation import request_translation

MAX_TERMS = 32


def content_words(units):
    """Request distinct alphabetic terms only, dropping known function words."""
    return tuple(dict.fromkeys(normalized(unit.text) for unit in units
                               if len(unit.text) >= 2 and unit.text.isalpha()
                               and normalized(unit.text) not in FUNCTION_WORDS))[:MAX_TERMS]


class MatrixSemantics:
    """Keep availability and translations local to one rendering job."""

    def __init__(self, source_language, dub_language):
        self.languages = source_language, dub_language
        self.available = None
        self.forward = {}
        self.reverse = {}

    def _request(self, languages, words):
        """Consult only the built-in offline translator; never initiate a download."""
        return request_translation({"sourceLanguage": languages[0], "targetLanguage": languages[1],
                                    "texts": list(words)}, timeout=12)

    def _translated(self, words, cache, languages):
        """Translate missing terms in one bounded batch and retain only complete responses."""
        missing = [word for word in words if word not in cache]
        if missing:
            reply = self._request(languages, missing)
            translated = reply.get("translations")
            if reply.get("status") != "ready" or not isinstance(translated, list) or len(translated) != len(missing):
                return False
            if any(not isinstance(value, str) for value in translated):
                return False
            cache.update((word, normalized(value.strip(" .!?。？！"))) for word, value in zip(missing, translated))
        return True

    def match(self, original, dubbed):
        """Accept only reciprocal lexical translations among the observed timed units."""
        source_lang, target_lang = self.languages
        if source_lang == target_lang:
            return set(), "same-language"
        if source_lang == "auto" or target_lang == "auto":
            return set(), "language-required"
        left, right = content_words(original), content_words(dubbed)
        if not left or not right:
            return set(), "no-timed-terms"
        reverse = target_lang, source_lang
        if self.available is None:
            self.available = (self._request(self.languages, ()).get("status") == "ready"
                              and self._request(reverse, ()).get("status") == "ready")
        if not self.available:
            return set(), "local-translator-unavailable"
        if not self._translated(left, self.forward, self.languages) or not self._translated(right, self.reverse, reverse):
            self.available = False
            return set(), "local-translation-failed"
        pairs = set()
        for word in left:
            translated = self.forward[word]
            if translated in right and self.reverse[translated] == word:
                pairs.add((word, translated))
        return pairs, "reciprocal-local-translation"
