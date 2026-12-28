"""Use the same measured layer for traversal and safe incremental reuse."""

from voice_studio.graph.agent_evidence import coverage_summary


_LAYERS = {
    "utterance": "speech", "pause": "speech", "overlap": "speech", "dialogue_draft": "speech",
    "shot": "shots", "audio_music": "audio", "audio_background": "audio", "audio_intonation": "audio",
    "face": "face", "person_observation": "face", "frame": "scene", "screen_region": "scene",
    "ui_element": "scene", "ui_connection": "scene", "ui_activity": "scene", "ui_panel": "scene",
    "text_observation": "scene", "screen_text": "scene", "frame_change": "scene",
    "object_observation": "scene", "object_alias": "scene",
}


def mark_gaps(meta, endpoint, gaps):
    """
    Record missing coverage for a reached observation on the source millisecond clock.
    """
    if endpoint["kind"] != "observation":
        return
    ref = endpoint["reference"]
    layer = _LAYERS.get(ref["kind"])
    if layer is None:
        gaps.add("unknown_layer")
        return
    start = ref["startMs"]
    end = max(start + 1, ref["endMs"])
    report = coverage_summary(meta["coverage"].get(layer, []), start, end)
    if report["gaps"] or "partial" in report["states"]:
        gaps.add(layer)
