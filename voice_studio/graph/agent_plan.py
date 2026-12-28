"""Check an external edit decision list. Never copy media, labels or dialogue from the reference."""

from jsonschema import Draft202012Validator, validators

from voice_studio.graph.media_graph_store import WINDOW_SQL, describe_source


def _object(fields, optional=()):
    """Declare a closed record so unreviewed script, path or command fields cannot pass through."""
    return {"type": "object", "properties": fields, "additionalProperties": False,
            "required": [name for name in fields if name not in optional]}


MS = {"type": "integer", "minimum": 0, "maximum": 2**53 - 1}
IDENTIFIER = {"type": "string", "pattern": "^[a-zA-Z0-9_.:-]+$", "maxLength": 128}
WINDOW = {"start_ms": MS, "end_ms": MS}
TRACKS = {"video": ("video", "image"), "overlay": ("video", "image"),
          "voice": ("audio",), "music": ("audio",)}
ASSET = _object({
    "id": IDENTIFIER, "kind": {"enum": ["video", "image", "audio"]},
    "duration_ms": MS, "sha256": {"type": "string", "pattern": "^[a-fA-F0-9]{64}$", "maxLength": 64},
    "permitted": {"type": "boolean"},
    "speech_ms": {"type": "array", "maxItems": 2048, "description": "Audio speech spans, [] for none.",
                  "items": {"type": "array", "minItems": 2, "maxItems": 2, "items": MS}},
}, optional=("speech_ms",))
REFERENCE = _object({
    **WINDOW, "node_ids": {"type": "array", "minItems": 1, "maxItems": 16, "uniqueItems": True,
                          "items": {"type": "string", "minLength": 1, "maxLength": 256}},
})
CLIP = _object({
    "track": {"enum": list(TRACKS)}, **WINDOW, "reference": {"oneOf": [REFERENCE, _object({"original": {"const": True}})]},
    "asset_id": IDENTIFIER, "asset_start_ms": MS, "asset_end_ms": MS,
    "shot_id": IDENTIFIER,
}, optional=("asset_id", "asset_start_ms", "asset_end_ms", "shot_id"))
PLAN_SCHEMA = _object({
    "duration_ms": MS,
    "assets": {"type": "array", "maxItems": 128, "items": ASSET,
               "description": "Caller-declared available original or licensed materials."},
    "clips": {"type": "array", "minItems": 1, "maxItems": 512, "items": CLIP,
              "description": "1x output spans with reference evidence and either asset offsets or a shot_id."},
})

# JSON Schema accepts floats such as 1.0 as integers. Snapshot clocks use exact integer milliseconds.
_TYPES = Draft202012Validator.TYPE_CHECKER.redefine("integer", lambda _, value: type(value) is int)
_VALIDATOR = validators.extend(Draft202012Validator, type_checker=_TYPES)(PLAN_SCHEMA)


def _assets(rows, reference_sha, issues):
    """Index declared media and check permissions, identity and the audio speech map."""
    assets = {}
    for index, asset in enumerate(rows):
        key = asset["id"]
        if key in assets:
            issues.append({"code": "duplicate_asset", "asset": index})
        assets[key] = asset
        if not asset["permitted"]:
            issues.append({"code": "asset_not_permitted", "asset": index})
        if asset["sha256"].lower() == reference_sha:
            issues.append({"code": "reference_reused", "asset": index})
        length = asset["duration_ms"]
        if not length:
            issues.append({"code": "asset_duration", "asset": index})
        if asset["kind"] == "audio" and "speech_ms" not in asset:
            issues.append({"code": "missing_speech_map", "asset": index})
        if any(not 0 <= start < end <= length for start, end in asset.get("speech_ms", [])):
            issues.append({"code": "speech_range", "asset": index})
    return assets


def _reference_issue(db, reference, duration):
    """Require each cited timed node to intersect the reference span, including point evidence."""
    if reference.get("original") is True:
        return None
    start, end = reference["start_ms"], reference["end_ms"]
    if not 0 <= start < end <= duration:
        return "reference_range"
    ids = reference["node_ids"]
    placeholders = ",".join("?" for _ in ids)
    row = db.execute(f"""
        SELECT count(*) FROM nodes WHERE id IN ({placeholders}) AND {WINDOW_SQL}
    """, (*ids, end, start, start)).fetchone()
    if row[0] != len(ids):
        return "reference_node_mismatch"
    return None


def _media_issue(clip, assets):
    """A clip is either a missing visual shot or a declared, unretimed section of one asset."""
    offsets = {"asset_id", "asset_start_ms", "asset_end_ms"}
    if "shot_id" in clip:
        if offsets.intersection(clip) or clip["track"] not in ("video", "overlay"):
            return "invalid_shot"
        return None
    if not offsets.issubset(clip) or clip["asset_id"] not in assets:
        return "missing_asset"
    asset = assets[clip["asset_id"]]
    if asset["kind"] not in TRACKS[clip["track"]]:
        return "wrong_asset_kind"
    left, right = clip["asset_start_ms"], clip["asset_end_ms"]
    if not 0 <= left < right <= asset["duration_ms"]:
        return "asset_range"
    if right - left != clip["end_ms"] - clip["start_ms"]:
        return "duration_mismatch"
    return None


def _continues(left, right):
    """Allow a split within speech only when playback is continuous on both clocks."""
    return (left is not None and right is not None and left["asset_id"] == right["asset_id"]
            and left["end_ms"] == right["start_ms"] and left["asset_end_ms"] == right["asset_start_ms"])


def _speech_issues(entries, assets, issues):
    """Check trims on the audio track alone. Picture cuts cannot interrupt an unsplit voice."""
    for pos, (index, clip) in enumerate(entries):
        previous = entries[pos - 1][1] if pos else None
        following = entries[pos + 1][1] if pos + 1 < len(entries) else None
        spans = assets[clip["asset_id"]].get("speech_ms", [])
        for offset, continuous in (("asset_start_ms", _continues(previous, clip)),
                                   ("asset_end_ms", _continues(clip, following))):
            cut = clip[offset]
            if not continuous and any(start < cut < end for start, end in spans):
                issues.append({"code": "speech_cut", "clip": index, "edge": offset})


def _tracks(tracks, assets, duration, issues):
    """Check half-open output intervals per track. Only the primary picture needs full coverage."""
    for name, entries in tracks.items():
        entries.sort(key=lambda item: (item[1]["start_ms"], item[0]))
        cursor = 0
        for index, clip in entries:
            start = clip["start_ms"]
            if start < cursor:
                issues.append({"code": "overlap", "track": name, "clip": index})
            elif name == "video" and start > cursor:
                issues.append({"code": "gap", "start_ms": cursor, "end_ms": start})
            cursor = max(cursor, clip["end_ms"])
        if name == "video" and cursor < duration:
            issues.append({"code": "gap", "start_ms": cursor, "end_ms": duration})
        if name in ("voice", "music"):
            _speech_issues(entries, assets, issues)


def validate_plan(store, snapshot_id: str, plan: dict) -> dict:
    """
    Check a caller's PLAN_SCHEMA against one MediaGraphStore snapshot, without rendering.

    All ranges use integer milliseconds. Reference timing is independent of output time.
    Visual clips are silent. Assets, rights and speech maps are caller declarations.
    Valid plans with pending shots are not ready. Malformed input returns a schema issue.
    """
    error = next(_VALIDATOR.iter_errors(plan), None)
    if error:
        return {"valid": False, "ready": False, "snapshot_id": snapshot_id, "shot_list": [],
                "issues": [{"code": "schema", "path": list(error.path), "rule": error.validator}]}
    duration = plan["duration_ms"]
    issues, shots = [], []
    tracks = {track: [] for track in TRACKS}
    with store.database(snapshot_id) as db:
        meta = store.manifest(db)
        if meta["snapshotId"] != snapshot_id or meta["kind"] != "video":
            raise ValueError("A pinned video snapshot is required.")
        if describe_source(meta["source"], [])["status"] != "available":
            issues.append({"code": "reference_unavailable"})
        if not duration:
            issues.append({"code": "result_duration"})
        assets = _assets(plan["assets"], meta["source"]["sha256"], issues)
        for index, clip in enumerate(plan["clips"]):
            if not 0 <= clip["start_ms"] < clip["end_ms"] <= duration:
                issues.append({"code": "result_range", "clip": index})
                continue
            ref_issue = _reference_issue(db, clip["reference"], meta["durationMs"])
            if ref_issue:
                issues.append({"code": ref_issue, "clip": index})
            media_issue = _media_issue(clip, assets)
            if media_issue:
                issues.append({"code": media_issue, "clip": index})
                continue
            if "shot_id" in clip:
                shots.append({"clip": index, "shot_id": clip["shot_id"], "track": clip["track"],
                              "start_ms": clip["start_ms"], "end_ms": clip["end_ms"],
                              "duration_ms": clip["end_ms"] - clip["start_ms"]})
            tracks[clip["track"]].append((index, clip))
    _tracks(tracks, assets, duration, issues)
    return {"valid": not issues, "ready": not issues and not shots, "snapshot_id": snapshot_id,
            "duration_ms": duration, "clip_count": len(plan["clips"]), "issues": issues[:64],
            "omitted_issues": max(0, len(issues) - 64), "shot_list": shots,
            "basis": "Timing and declared inventory only. No rights, transcript or originality verification."}
