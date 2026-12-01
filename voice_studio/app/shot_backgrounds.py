"""Read source-bound background stills published for selected video intervals."""

import json
from pathlib import Path
import re


SOURCE = re.compile(r"[a-f0-9]{64}")
IMAGE = re.compile(r"/api/shot-background-image/([a-f0-9]{64})/([1-9][0-9]{0,3})\.png")
MAX_MANIFEST_BYTES = 256 * 1024
KINDS = {"reconstructed", "approximate", "source-frame"}


def background_path(workspace, source, filename):
    """Resolve a fixed filename inside the active workspace's background directory."""
    if not SOURCE.fullmatch(source):
        return None
    root = (Path(workspace).resolve() / "shot-backgrounds")
    path = root / source / filename
    try:
        resolved = path.resolve()
        if resolved == path and resolved.is_file():
            return resolved
    except (OSError, RuntimeError):
        pass
    return None


def shot_background(workspace, source, time_ms):
    """Find the saved plate whose half-open source interval contains this frame."""
    path = background_path(workspace, source, "manifest.json")
    if path is None:
        return None
    try:
        with path.open("rb") as handle:
            raw = handle.read(MAX_MANIFEST_BYTES + 1)
        if len(raw) > MAX_MANIFEST_BYTES:
            return None
        data = json.loads(raw)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("sourceDigest") != source:
        return None
    shots = data.get("shots")
    if not isinstance(shots, list):
        return None
    for row in shots:
        if not isinstance(row, dict):
            continue
        start, end, number, kind = (row.get(key) for key in ("startMs", "endMs", "number", "kind"))
        if not all(type(value) is int for value in (start, end, number)):
            continue
        if not 0 <= start <= time_ms < end or not 1 <= number <= 9999:
            continue
        if not isinstance(kind, str) or kind not in KINDS:
            continue
        if background_path(workspace, source, f"{number}.png") is None:
            continue
        return {"startMs": start, "endMs": end, "kind": kind,
                "imageUrl": f"/api/shot-background-image/{source}/{number}.png"}
    return None


def serve_background(handler, url):
    """Expose an exact-source manifest lookup and the corresponding local PNG."""
    from urllib.parse import parse_qs

    workspace = handler.server.studio.root
    if url.path == "/api/shot-background":
        query = parse_qs(url.query)
        source = query.get("source", [""])[0]
        stamp = query.get("at_ms", [""])[0]
        if not stamp.isascii() or not stamp.isdecimal() or len(stamp) > 9:
            handler.reply(400, {"error": "Нужен таймкод кадра."})
            return
        handler.reply(200, {"background": shot_background(workspace, source, int(stamp))})
        return
    if match := IMAGE.fullmatch(url.path):
        if path := background_path(workspace, match[1], f"{match[2]}.png"):
            handler.file(path, "image/png")
            return
    handler.reply(404, {"error": "Очищенный фон недоступен."})
