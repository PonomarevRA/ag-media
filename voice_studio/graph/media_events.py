"""Query saved graph observations and changes without rescanning the original."""

import json
from math import hypot
import re
from typing import NamedTuple

from voice_studio.graph.media_events_tracks import COLORS, HEX, MOTIONS, color_match, motion_witness
from voice_studio.graph.media_graph_interval import SECTIONS, coverage_brief
from voice_studio.graph.media_graph_model import box_coordinates
from voice_studio.graph.media_graph_store import MAX_WINDOW_MS, neighbors_of, page_limit

CHANGES = (*SECTIONS["events"], "ui_activity", "utterance", "object_track")
EVENTS = (*CHANGES, "text_observation", "object_observation", "object_alias",
          "screen_region", "ui_element", "person_observation", "audio_intonation")
SPATIAL = ("object_observation", "person_observation", "text_observation", "ui_element", "screen_region")
SCAN_LIMIT = 2048


class EventFilters(NamedTuple):
    """Validated conjunction reused across every row of one bounded page."""

    label: re.Pattern | None
    color: str | None
    motion: str | None
    near: re.Pattern | None
    before_event: str | None


def placeholders(values):
    """Build SQLite bind markers for a non-empty fixed or validated kind list."""
    return ",".join("?" for _ in values)


def event(row, data=None):
    """Return bounded source facts; never expose arbitrary mod payloads as labels."""
    result = {"id": row["id"], "kind": row["kind"], "label": row["label"][:240],
              "startMs": row["start_ms"], "endMs": row["end_ms"]}
    if data is None:
        data = json.loads(row["data"])
    if box := box_coordinates(data.get("box")):
        result["box"] = box
    for field in ("score", "horizontal", "vertical", "zoom", "regionKind", "count", "previousStateMs"):
        if type(data.get(field)) in (int, float, str):
            result[field] = data[field][:80] if isinstance(data[field], str) else data[field]
    return result


def spatial_neighbors(db, item, near, limit):
    """Find measured boxes at the exact same source sample, by normalized edge gap."""
    if item["kind"] not in SPATIAL or "box" not in item:
        return []
    rows = db.execute(f"""
        SELECT * FROM nodes WHERE start_ms=? AND id<>? AND kind IN ({placeholders(SPATIAL)})
        ORDER BY rowid
    """, (item["startMs"], item["id"], *SPATIAL))
    left, top, width, height = item["box"]
    result = []
    for row in rows:
        if near and not near.search(row["label"].casefold()):
            continue
        neighbor = event(row)
        if "box" not in neighbor:
            continue
        other_left, other_top, other_width, other_height = neighbor["box"]
        dx = max(0, left - other_left - other_width, other_left - left - width)
        dy = max(0, top - other_top - other_height, other_top - top - height)
        distance = hypot(dx, dy)
        if distance <= .1000001:
            result.append({**neighbor, "boxGap": round(distance, 5)})
            if len(result) == limit:
                break
    return result


def criteria(label, kind, color, motion, near, before_event):
    """Validate all filters before opening the database, including on an empty graph."""
    for term in (label, kind, color, motion, near, before_event):
        if term is not None and (not isinstance(term, str) or not term.strip() or len(term) > 160):
            raise ValueError("Filters must be nonempty strings of up to 160 characters.")
    if motion and motion not in MOTIONS:
        raise ValueError("Motion must be one of " + ", ".join(sorted(MOTIONS)))
    if color and color not in COLORS and not HEX.fullmatch(color):
        raise ValueError("Expected #rrggbb or " + ", ".join(sorted(COLORS)))
    if (color or motion) and kind not in (None, "object_observation"):
        raise ValueError("Color and motion require object_observation.")
    if near and kind and kind not in SPATIAL:
        raise ValueError("Proximity requires a sampled box kind.")
    if color or motion:
        return ("object_observation",)
    if kind:
        return (kind,)
    return SPATIAL if near else EVENTS


def matching_event(db, row, filters, start_ms, end_ms, previous, continuing):
    """Update motion history even for rejected colors, then require all witnesses."""
    matches_label = not filters.label or filters.label.search(row["label"].casefold())
    if not matches_label and not filters.motion:
        return None
    data = json.loads(row["data"])
    item = event(row, data)
    if filters.motion:
        movement = motion_witness(db, row, item.get("box"), start_ms, previous, continuing)
        if not matches_label or not movement or filters.motion not in movement["directions"]:
            return None
        item["motionMatch"] = movement
    if filters.color:
        witness = color_match(data, filters.color)
        if not witness:
            return None
        item["colorMatch"] = witness
    if filters.near:
        neighbors = spatial_neighbors(db, item, filters.near, 1)
        if not neighbors:
            return None
        item["nearMatch"] = neighbors[0]
    if filters.before_event:
        next_row = db.execute("""
            SELECT * FROM nodes WHERE kind=? AND start_ms>=? AND start_ms<? AND start_ms<=?
            ORDER BY start_ms, rowid LIMIT 1
        """, (filters.before_event, item["endMs"], end_ms, item["endMs"] + 5000)).fetchone()
        if not next_row:
            return None
        item["beforeMatch"] = event(next_row)
    return item


def event_page(store, snapshot_id, start_ms, end_ms, kinds, limit, after, *, filters=None):
    """Page by (source time,rowid); cap inspected candidates even for rare predicates."""
    page_limit(limit, after)
    if limit > 50 or after >= 2**63:
        raise ValueError("Expected a limit of 1–50 and a valid nextAfter cursor.")
    with store.database(snapshot_id) as db:
        metadata = store.manifest(db)
        if (type(start_ms) is not int or type(end_ms) is not int or
                not 0 <= start_ms < end_ms <= metadata["durationMs"] or end_ms - start_ms > MAX_WINDOW_MS):
            raise ValueError("Expected up to 300000 ms within the source.")
        anchor = -1
        if after:
            cursor = db.execute("SELECT start_ms FROM nodes WHERE rowid=?", (after,)).fetchone()
            if not cursor or cursor[0] is None:
                raise ValueError("Invalid nextAfter cursor.")
            anchor = cursor[0]
        interval = "end_ms>?" if filters is not None else "start_ms>=?"
        previous = {}
        track_sql = ""
        if filters and filters.motion:
            track_sql = """, (SELECT target FROM edge_refs WHERE source=nodes.id
                              AND relation='sample_of' LIMIT 1) AS track_id"""
        rows = db.execute(f"""
            SELECT rowid AS cursor,* {track_sql} FROM nodes WHERE kind IN ({placeholders(kinds)})
            AND start_ms<? AND {interval} AND (start_ms,rowid)>(?,?)
            ORDER BY start_ms,rowid LIMIT ?
        """, (*kinds, end_ms, start_ms, anchor, after, SCAN_LIMIT + 1))
        items = []
        last, more, inspected = None, False, 0
        for row in rows:
            if inspected == SCAN_LIMIT:
                more = True
                break
            if filters is None:
                match = event(row)
            else:
                match = matching_event(db, row, filters, start_ms, end_ms, previous, bool(after))
            if match and len(items) == limit:
                more = True
                break
            if match:
                items.append(match)
            inspected += 1
            last = row["cursor"]
    return {"snapshotId": snapshot_id, "startMs": start_ms, "endMs": end_ms,
            "items": items, "nextAfter": last if more else None, "inspected": inspected,
            "coverage": coverage_brief(metadata.get("coverage", {}), start_ms, end_ms),
            "basis": "sampled evidence; unmatched or unmeasured does not imply absence"}


def phrase(term):
    """Keep punctuation literal and distinguish a car from a carrot."""
    if term:
        return re.compile(r"(?<!\w)" + re.escape(term.casefold()) + r"(?!\w)")
    return None


def event_search(store, snapshot_id, start_ms, end_ms, *, label=None, kind=None, color=None, motion=None,
                 near=None, before_event=None, limit=20, after=0):
    """Search timed evidence intersecting a half-open source interval."""
    kinds = criteria(label, kind, color, motion, near, before_event)
    filters = EventFilters(phrase(label), color and color.lower(), motion, phrase(near), before_event)
    return event_page(store, snapshot_id, start_ms, end_ms, kinds, limit, after, filters=filters)


def change_timeline(store, snapshot_id, start_ms, end_ms, *, limit=20, after=0):
    """List observed event starts, excluding carried-over states from preceding windows."""
    return event_page(store, snapshot_id, start_ms, end_ms, CHANGES, limit, after)


def scene_relations(store, snapshot_id, node_id, *, limit=20):
    """Keep stored edges separate from measured co-occurrence and screen proximity."""
    page_limit(limit, 0)
    if limit > 50:
        raise ValueError("Expected a limit of 1–50.")
    with store.database(snapshot_id) as db:
        row = db.execute("SELECT * FROM nodes WHERE id=?", (node_id,)).fetchone()
        if not row:
            raise ValueError("Unknown node ID in this snapshot.")
        item = event(row)
        stored = neighbors_of(db, node_id, limit, 0)
        spatial = spatial_neighbors(db, item, None, limit + 1)
        temporal = []
        if item["startMs"] is not None:
            rows = db.execute(f"""
                SELECT * FROM nodes WHERE start_ms<? AND end_ms>? AND id<>?
                  AND kind IN ({placeholders(EVENTS)}) ORDER BY start_ms,rowid LIMIT ?
            """, (item["endMs"], item["startMs"], node_id, *EVENTS, limit + 1))
            temporal = [event(other) for other in rows]
    return {"snapshotId": snapshot_id, "node": item, "stored": stored,
            "overlapping": temporal[:limit], "nearby": spatial[:limit],
            "overlappingTruncated": len(temporal) > limit, "nearbyTruncated": len(spatial) > limit,
            "basis": "stored graph links separate from interval overlaps and normalized box gaps; no causality"}
