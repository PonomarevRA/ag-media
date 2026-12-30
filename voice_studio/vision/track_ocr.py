"""Select temporal video analysis from the immutable mod snapshot for this run."""

import os

from voice_studio.core.container_sdk import allowed


def enabled():
    """Activate short-event analysis only for opted-in assist runs."""
    from voice_studio.mod_runtime import current_snapshot

    if "AC29_UNIFIED" in os.environ:
        return os.environ["AC29_UNIFIED"] == "1"
    record = current_snapshot().to_wire()["mods"].get("builtin.frame-changes", {})
    settings = record.get("settings", {})
    return bool(record.get("enabled") and settings.get("mode") == "assist"
                and settings.get("trackOcr") is True)


def use_graph():
    """Honor the AG Container switch even when short-event detection is enabled."""
    return allowed() and enabled()


def configure_worker(env, active):
    """Pass tracking options to one private process without changing concurrent jobs."""
    # Never forward an external library path or another worker's memory policy.
    for key in ("AG_CONTAINER_DELTA_LIB", "AG_CONTAINER_DELTA_MODE",
                "AG_CONTAINER_ORT_MEMORY", "AG_CONTAINER_REC_COLUMNS"):
        env.pop(key, None)
    if active:
        env.update(AG_CONTAINER_DELTA_MODE="exact", AG_CONTAINER_ORT_MEMORY="both",
                   AG_CONTAINER_REC_COLUMNS="2048")
        env.update(AC29_UNIFIED="1", AC13_TRACK="exact")
        env.setdefault("AC13_MEMORY_MIB", "1280")
    else:
        env.pop("AC29_UNIFIED", None)
