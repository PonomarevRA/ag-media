"""Expose structured, read-only temporal queries over a pinned Studio graph."""

from pydantic import StrictInt

from voice_studio.graph.media_events import change_timeline, event_search, scene_relations
from voice_studio.graph.media_events_tracks import track_compare


def register_event_tools(mcp, store, read_lane):
    """Reuse the graph reader queue; never start analysis or access original media."""

    @mcp.tool()
    @read_lane.offload
    def media_event_search(snapshot_id: str, start_ms: StrictInt, end_ms: StrictInt,
                           label: str | None = None, kind: str | None = None,
                           color: str | None = None, motion: str | None = None,
                           near: str | None = None, before_event: str | None = None,
                           limit: StrictInt = 20, after: StrictInt = 0) -> dict:
        """Find timed evidence matching ALL filters in [start_ms,end_ms), up to 5 minutes.
        Use case-insensitive whole-word phrases and exact graph kinds. Color (basic English
        hue or #rrggbb) and motion restrict to object observations. Motion: left/right,
        up/down, approaching/receding (apparent size only), still. Near: label phrase
        within a normalized box gap of 0.1 at the same sample. Before_event: a graph kind
        starting within 5 seconds after the match ends, in this window. Limit 1–50.
        Repeat with nextAfter until null, even if a bounded scan returns no items.
        """
        return event_search(store, snapshot_id, start_ms, end_ms, label=label, kind=kind,
                            color=color, motion=motion, near=near, before_event=before_event,
                            limit=limit, after=after)

    @mcp.tool()
    @read_lane.offload
    def media_change_timeline(snapshot_id: str, start_ms: StrictInt, end_ms: StrictInt,
                              limit: StrictInt = 20, after: StrictInt = 0) -> dict:
        """Page change markers, shot, object-track, speech and sound starts in [start_ms,end_ms).
        Limit 1–50, up to 5 minutes. Starts are sampled observations, not proof of onset.
        """
        return change_timeline(store, snapshot_id, start_ms, end_ms, limit=limit, after=after)

    @mcp.tool()
    @read_lane.offload
    def media_scene_relations(snapshot_id: str, node_id: str, limit: StrictInt = 20) -> dict:
        """Inspect stored graph edges and separately inferred temporal/spatial neighbors.
        Up to 1–50 per group. Co-occurrence and proximity do not prove causation or identity.
        """
        return scene_relations(store, snapshot_id, node_id, limit=limit)

    @mcp.tool()
    @read_lane.offload
    def media_track_compare(snapshot_id: str, left_id: str, right_id: str) -> dict:
        """Compare two distinct object_track IDs, including across shots. Return measured
        source views, conflicting labels, color and local-part witnesses. No identity merge.
        """
        return track_compare(store, snapshot_id, left_id, right_id)
