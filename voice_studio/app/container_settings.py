"""One durable AG Container opt-out per Studio workspace, shared by all its tabs."""
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from time import monotonic

from voice_studio import graph_service, service_pool
from voice_studio.core import container_sdk

MAX_BYTES = 128
_FILE = "ag-container.json"
_LOCK = Lock()


def _flag(pairs):
    """Accept exactly one boolean. Duplicate keys and launch options are invalid."""
    if len(pairs) != 1 or pairs[0][0] != "enabled" or type(pairs[0][1]) is not bool:
        raise ValueError("Expected a single enabled boolean.")
    return dict(pairs)


def _decode(raw):
    """Restrict the preference to a bounded JSON object, including on disk."""
    if len(raw) > MAX_BYTES:
        raise ValueError("Invalid ag-container setting.")
    data = json.loads(raw.decode("utf-8"), object_pairs_hook=_flag)
    if type(data) is not dict:
        raise ValueError("Expected an object.")
    return data["enabled"]


def configure(root):
    """Apply the workspace choice before configuring model services or starting threads."""
    try:
        with (root / _FILE).open("rb") as source:
            enabled = _decode(source.read(MAX_BYTES + 1))
    except FileNotFoundError:
        enabled = True
    except (ValueError, OSError):
        # A damaged or inaccessible opt-out must not silently turn the service back on.
        enabled = False
    os.environ["AG_MEDIA_USE_CONTAINER"] = "1" if enabled else "0"
    container_sdk.sdk_root.cache_clear()


def _state():
    """Report the preference separately from forced local mode and temporary fallback."""
    backend = graph_service.select_backend()
    planner = graph_service.PLANNER
    if backend == planner.backend and monotonic() < planner.retry_at:
        backend = "local"
    return {"enabled": container_sdk.allowed(), "backend": backend}


def read():
    """Do not launch a worker merely to display the settings page."""
    with _LOCK:
        return _state()


def update(root, raw):
    """Commit first. A failed disk write leaves the current planner and setting intact."""
    enabled = _decode(raw)
    with _LOCK:
        output = NamedTemporaryFile(dir=root, mode="w", encoding="utf-8", delete=False)
        path = Path(output.name)
        try:
            with output:
                json.dump({"enabled": enabled}, output)
            path.replace(root / _FILE)
        finally:
            path.unlink(missing_ok=True)
        changed = enabled != container_sdk.allowed()
        os.environ["AG_MEDIA_USE_CONTAINER"] = "1" if enabled else "0"
        if changed:
            container_sdk.sdk_root.cache_clear()
            graph_service.PLANNER.close()
            if enabled and os.getenv("AG_MEDIA_PILOT") == "1":
                service_pool.configure()
        return _state()
