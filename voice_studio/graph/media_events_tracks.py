"""Bounded comparisons of sampled, shot-local object tracks."""

from colorsys import rgb_to_hsv
import json
from math import hypot
import re

from voice_studio.graph.media_graph_model import box_coordinates
from voice_studio.graph.object_reconciliation import color_conflict, dominant_color, gallery, pair_evidence, valid_number
from voice_studio.vision.vehicle_evidence import validated_body_color

MOTIONS = {"left", "right", "up", "down", "approaching", "receding", "still"}
HUES = ((15, "red"), (45, "orange"), (75, "yellow"), (165, "green"), (195, "cyan"),
        (255, "blue"), (285, "purple"), (345, "pink"), (360, "red"))
COLORS = {name for _, name in HUES} | {"black", "white", "gray"}
HEX = re.compile("#[a-fA-F0-9]{6}")
MAX_SAMPLES = 512


def hue_name(hue):
    """Classify a normalized hue on a wraparound color wheel."""
    return next(name for end, name in HUES if hue % 1 * 360 < end)


def palette(data):
    """Keep up to five measured sRGB swatches and their source shares."""
    result = []
    swatches = data.get("objectPalette")
    if isinstance(swatches, list):
        for swatch in swatches[:5]:
            if not isinstance(swatch, dict):
                continue
            rgb, share = swatch.get("hex"), swatch.get("share")
            if not isinstance(rgb, str) or not HEX.fullmatch(rgb) or not valid_number(share, 0, 1):
                continue
            hue, saturation, brightness = rgb_to_hsv(*(value / 255 for value in bytes.fromhex(rgb[1:])))
            if brightness < .16:
                name = "black"
            elif saturation < .19:
                name = "white" if brightness > .8 else "gray"
            else:
                name = hue_name(hue)
            result.append({"name": name, "hex": rgb.lower(), "share": share})
    return result


def color_match(data, color):
    """Prefer a measured vehicle body hue over a named crop color, including background."""
    body = validated_body_color(data.get("vehicleBodyColor"))
    if body and not color.startswith("#"):
        if hue_name(body["hue"]) == color:
            return {"basis": "vehicle-body", "name": color, **body}
        return None
    for swatch in palette(data):
        if swatch["share"] >= .1 and color in (swatch["name"], swatch["hex"]):
            return {"basis": "crop-palette", **swatch}
    return None


def motion_witness(db, row, box, start_ms, previous_by_track, continuing):
    """Keep one previous sample per track, looking behind a page boundary only once."""
    track = row["track_id"]
    if not track:
        return None
    previous = previous_by_track.get(track)
    if previous is None and continuing:
        prior = db.execute("""
            SELECT prev.id, prev.start_ms, prev.data FROM edge_refs sample
            JOIN nodes prev ON prev.id=sample.source
            WHERE sample.target=? AND sample.relation='sample_of'
              AND prev.kind='object_observation' AND prev.start_ms>=? AND prev.start_ms<?
            ORDER BY prev.start_ms DESC, prev.rowid DESC LIMIT 1
        """, (track, start_ms, row["start_ms"])).fetchone()
        if prior:
            previous = (prior["id"], prior["start_ms"], box_coordinates(json.loads(prior["data"]).get("box")))
    previous_by_track[track] = (row["id"], row["start_ms"], box)
    if not previous or not box or previous[1] >= row["start_ms"]:
        return None
    prior_id, prior_ms, old = previous
    if not old or not old[2] * old[3]:
        return None
    dx = (box[0] - old[0]) + (box[2] - old[2]) / 2
    dy = (box[1] - old[1]) + (box[3] - old[3]) / 2
    scale = (box[2] * box[3]) / (old[2] * old[3])
    directions = []
    if abs(dx) >= .02:
        directions.append("left" if dx < 0 else "right")
    if abs(dy) >= .02:
        directions.append("up" if dy < 0 else "down")
    if scale >= 1.2 or scale <= .8:
        directions.append("approaching" if scale >= 1.2 else "receding")
    if hypot(dx, dy) < .02 and .9 <= scale <= 1.1:
        directions.append("still")
    return {"basis": "screen-box-delta", "trackId": track,
            "fromId": prior_id, "fromMs": prior_ms, "directions": directions,
            "dx": round(dx, 5), "dy": round(dy, 5), "areaRatio": round(scale, 5)}


def track_views(db, track_id):
    """Read the track's shot, profile, label alternatives and time-spread views."""
    row = db.execute("SELECT label,data FROM nodes WHERE kind='object_track' AND id=?", (track_id,)).fetchone()
    if not row:
        raise ValueError("Expected an object_track ID in the selected snapshot.")
    shot = db.execute("SELECT target FROM edge_refs WHERE source=? AND relation='in_shot'", (track_id,)).fetchone()
    profile = db.execute("""
        SELECT n.id, n.label, n.data FROM edge_refs e JOIN nodes n ON e.target=n.id
        WHERE e.source=? AND e.relation='part_of_profile' AND n.kind='object_profile'
    """, (track_id,)).fetchone()
    samples = db.execute("""
        SELECT n.id, n.label, n.start_ms, n.data FROM edge_refs e JOIN nodes n ON e.source=n.id
        WHERE e.target=? AND e.relation='sample_of' AND n.kind='object_observation'
        ORDER BY n.start_ms,n.rowid LIMIT ?
    """, (track_id, MAX_SAMPLES + 1))
    candidates = []
    truncated = False
    for index, sample in enumerate(samples):
        if index == MAX_SAMPLES:
            truncated = True
            break
        data = json.loads(sample["data"])
        if box_coordinates(data.get("box")):
            candidates.append({"id": sample["id"], "label": sample["label"],
                               "startMs": sample["start_ms"], "data": data})
    representative = json.loads(row["data"]).get("representative") or {}
    views = gallery(("", [{"id": track_id}], ""), {track_id: candidates}, [representative.get("observationId")])
    result = {"trackId": track_id, "shotId": shot[0] if shot else None, "label": row["label"][:240],
              "profileId": None, "samplesTruncated": truncated, "views": []}
    if profile:
        facts = json.loads(profile["data"])
        labels = list(dict.fromkeys(entry["label"][:240] for entry in facts.get("labels", [])))
        result.update(profileId=profile["id"], profileLabel=profile["label"][:240],
                      profileLabels=labels[:8], hasLabelConflict=facts.get("hasLabelConflict"))
    for sample in views:
        data = sample["data"]
        result["views"].append({"observationId": sample["id"], "timeMs": sample["startMs"],
                                "box": data["box"], "palette": palette(data),
                                "vehicleBodyColor": validated_body_color(data.get("vehicleBodyColor"))})
    return result, views


def shared_swatches(left, right):
    """Report recurring crop colors with counts, not a purported identity probability."""
    counts = []
    for track in (left, right):
        palette_counts = {}
        for view in track["views"]:
            for name in {part["name"] for part in view["palette"] if part["share"] >= .1}:
                palette_counts[name] = palette_counts.get(name, 0) + 1
        counts.append(palette_counts)
    if not all(counts):
        return None
    names = sorted(counts[0].keys() & counts[1].keys())
    return [{"name": name, "leftViews": counts[0][name], "rightViews": counts[1][name]} for name in names]


def track_compare(store, snapshot_id, left_id, right_id):
    """Compare two measured galleries without inferring identity from color or class."""
    if left_id == right_id:
        raise ValueError("Expected two distinct track IDs.")
    with store.database(snapshot_id) as db:
        left, first = track_views(db, left_id)
        right, second = track_views(db, right_id)
    same_profile = None
    if left["profileId"] and right["profileId"]:
        same_profile = left["profileId"] == right["profileId"]
    conflict = None
    if any(map(dominant_color, first)) and any(map(dominant_color, second)):
        conflict = color_conflict(first, second)
    return {"snapshotId": snapshot_id, "left": left, "right": right,
            "sameStoredProfile": same_profile, "differentTrackLabels": left["label"].casefold() != right["label"].casefold(),
            "dominantCropConflictDetected": conflict, "sharedCropColors": shared_swatches(left, right),
            "partWitness": pair_evidence(first, second) or pair_evidence(second, first),
            "basis": "sampled galleries; no matching witness is not evidence of different identities"}
