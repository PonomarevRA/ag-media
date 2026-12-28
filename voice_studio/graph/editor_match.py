"""Check explicitly typed constraints. Creative and factual judgments stay outside this check."""

import re


def _words(value):
    """Match tokens, including non-Latin letters, without accepting word fragments."""
    return re.findall(r"[^\W_]+", value.casefold().replace("ё", "е"))


def _line(story, pos):
    scenes = story.get("scenes")
    if isinstance(scenes, list) and scenes and isinstance(scenes[pos], dict):
        return scenes[pos].get("line")
    return None


def _matches(field, expected, actual):
    """Compare categorical values strictly and word conditions on whole tokens."""
    if field not in ("opening_excludes", "last_word"):
        return type(expected) is type(actual) and expected == actual
    if not isinstance(actual, str):
        return False
    tokens, target = _words(actual), _words(expected)
    if not tokens or not target:
        return False
    if field == "opening_excludes":
        return tokens[:len(target)] != target
    return len(target) == 1 and target[0] in tokens


def compare(decisions, story, objects=None):
    """Report each failed key with its origin. Film cuts use integer output ms."""
    errors = []
    for entry in decisions:
        obj, field = entry["object_id"], entry["field"]
        source = story if obj == "film" else (objects or {}).get(obj, {})
        if field in ("opening_excludes", "last_word"):
            actual = _line(source, 0 if field == "opening_excludes" else -1)
        else:
            actual = source.get(field)
        if not _matches(field, entry["value"], actual):
            errors.append(dict(object_id=obj, field=field, expected=entry["value"],
                               actual=actual, event_id=entry["event_id"]))
    return errors
