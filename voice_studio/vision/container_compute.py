"""Use the optional ag-container SDK at pure, independently measurable graph boundaries."""
import os

from voice_studio.core import container_sdk
from voice_studio import inference_pilot as pilot


def attach(detector):
    """Own one cache per scene. Never share a view, model or stream across requests."""
    mode = os.getenv("AG_CONTAINER_ADAPTIVE", "")
    if not container_sdk.allowed() or mode not in ("auto", "on", "off") or not pilot.enabled():
        return
    try:
        from ag_container.adaptive import AdaptiveGraph
    except ImportError:
        pilot.event("container_graph_unavailable", reason="sdk")
        return
    detector.compute = AdaptiveGraph("scene/nanodet/416", mode=mode, max_bytes=32 << 20)


def report(detector):
    """Count actual forwards separately from Studio's logical view counters."""
    graph = getattr(detector, "compute", None)
    if graph is not None:
        pilot.event("container_graph", **graph.stats())
