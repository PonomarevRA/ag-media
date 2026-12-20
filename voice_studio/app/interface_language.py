"""Workspace-scoped interface preferences shared by desktop and browser loopback ports."""

import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from threading import Lock

MAX_PACK_BYTES = 1024 * 1024
MAX_PACKS = 10
MAX_REQUEST_BYTES = MAX_PACK_BYTES + 1024
_MAX_STATE_BYTES = MAX_PACKS * MAX_PACK_BYTES + 1024
_FILENAME = "interface-language.json"
_BUILTINS = ("ru", "en")
_CODE = re.compile(r"[a-z]{2,3}(?:-[A-Z][a-z]{3})?(?:-(?:[A-Z]{2}|[0-9]{3}))?")
# Keep control and bidirectional formatting characters out of selector labels.
_NAME_CONTROLS = re.compile(r"[\x00-\x1f\x7f-\x9f\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]")
_PLACEHOLDER = re.compile(r"\{[0-9]+\}")
_RESERVED = {"__proto__", "prototype", "constructor"}
_WRITE_LOCK = Lock()


def _unique_object(pairs):
    """Reject ambiguous JSON objects, including duplicate translation keys."""
    result = {}
    for key, value in pairs:
        if key in result or key in _RESERVED:
            raise ValueError("Invalid or repeated interface language key.")
        result[key] = value
    return result


def _decode(raw):
    """Accept UTF-8 JSON objects only and bound malformed input failures to a client error."""
    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object)
    except (ValueError, RecursionError) as error:
        raise ValueError("Invalid interface language JSON.") from error
    if not isinstance(value, dict):
        raise ValueError("Expected an interface language object.")
    return value


def _encode(data):
    """Measure and store the same compact UTF-8 representation, rejecting lone surrogates."""
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _text(value, limit):
    """Check the Unicode character limit without changing whitespace in translation keys."""
    return isinstance(value, str) and len(value) <= limit and bool(value.strip())


def _pack_code(pack):
    """Validate a data-only translation pack and return its case-sensitive locale tag."""
    if not isinstance(pack, dict) or set(pack) != {"locale", "name", "messages"}:
        raise ValueError("Expected locale, name and messages.")
    code = pack["locale"]
    if not isinstance(code, str) or not _CODE.fullmatch(code) or code in _BUILTINS:
        raise ValueError("Invalid or reserved interface language.")
    if not _text(pack["name"], 60) or _NAME_CONTROLS.search(pack["name"]):
        raise ValueError("Expected a language name of 1–60 characters.")
    messages = pack["messages"]
    if not isinstance(messages, dict) or not 1 <= len(messages) <= 6000:
        raise ValueError("Expected 1–6000 translations.")
    for key, value in messages.items():
        if not _text(key, 1000) or not _text(value, 2000):
            raise ValueError("Invalid interface translation.")
        if sorted(_PLACEHOLDER.findall(key)) != sorted(_PLACEHOLDER.findall(value)):
            raise ValueError("Translation placeholders do not match.")
    if len(_encode(pack)) > MAX_PACK_BYTES:
        raise ValueError("Language pack exceeds 1 MiB.")
    return code


def _validate_locale(locale, installed):
    """Permit automatic selection, either built-in language, or an installed pack."""
    if locale is None:
        return
    if not isinstance(locale, str) or (locale not in _BUILTINS and locale not in installed):
        raise ValueError("Unknown interface language.")


def read(root):
    """Read validated presentation settings, leaving absent files and speech settings untouched."""
    path = root / _FILENAME
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError("Invalid interface language file.")
    try:
        with path.open("rb") as stream:
            raw = stream.read(_MAX_STATE_BYTES + 1)
    except FileNotFoundError:
        return {"locale": None, "packs": []}
    if len(raw) > _MAX_STATE_BYTES:
        raise ValueError("Interface language file is too large.")
    state = _decode(raw)
    if set(state) != {"locale", "packs"}:
        raise ValueError("Invalid interface language settings.")
    packs = state["packs"]
    if not isinstance(packs, list) or len(packs) > MAX_PACKS:
        raise ValueError("Invalid interface language list.")
    codes = [_pack_code(pack) for pack in packs]
    if len(set(codes)) != len(codes):
        raise ValueError("Repeated interface language.")
    _validate_locale(state["locale"], codes)
    return state


def _apply(state, action):
    """Apply one change, retaining other packs and clearing a removed active locale."""
    packs = {pack["locale"]: pack for pack in state["packs"]}
    if action.keys() == {"locale"}:
        locale = action["locale"]
        _validate_locale(locale, packs)
        state["locale"] = locale
    elif action.keys() == {"install"}:
        pack = action["install"]
        code = _pack_code(pack)
        if code not in packs and len(packs) >= MAX_PACKS:
            raise ValueError("At most 10 interface language packs are allowed.")
        packs[code] = pack
    elif action.keys() == {"remove"}:
        code = action["remove"]
        if not isinstance(code, str) or code not in packs:
            raise ValueError("Unknown interface language pack.")
        del packs[code]
        if state["locale"] == code:
            state["locale"] = None
    else:
        raise ValueError("Choose one interface language operation.")
    state["packs"] = list(packs.values())


def update(root, raw):
    """Serialize read-modify-write requests and atomically publish the complete new state."""
    action = _decode(raw)
    # The workspace lock excludes other Studio processes, but HTTP requests run in threads.
    with _WRITE_LOCK:
        state = read(root)
        _apply(state, action)
        stream = NamedTemporaryFile(dir=root, delete=False)
        temporary = Path(stream.name)
        try:
            with stream:
                stream.write(_encode(state))
            temporary.replace(root / _FILENAME)
        finally:
            temporary.unlink(missing_ok=True)
        return state
