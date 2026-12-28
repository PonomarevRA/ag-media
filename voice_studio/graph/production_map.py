"""Map a user's production to source evidence without treating a hypothesis as a fact."""

from voice_studio.graph.agent_occurrence import occurrence_reference
from voice_studio.graph.editor_ledger import resolve
from voice_studio.graph.editor_validation import validate_edit
from voice_studio.graph.trace_links import production_claim_id
from voice_studio.graph.video_history_events import check_text


def _technique(key, value):
    """Separate the editable display label from its graph identity."""
    if value is None:
        return None, None
    group = None
    if isinstance(value, dict):
        if set(value) != {"label", "group"}:
            raise ValueError("Expected a technique string or label and group")
        group = value["group"]
        check_text(group, "group", 128)
        value = value["label"]
    check_text(value, "claim", 128)
    return value, production_claim_id(key, group)


def _links(store, draft, key, reference, claim, cache):
    """Suggest edges for explicit publication. Never replace the user's graph on a read."""
    clip = {"kind": "clip", "id": key}
    origin = clip
    edges = []
    if claim is not None:
        origin = {"kind": "claim", "id": claim}
        edges.append((clip, "motivated_by", origin))
    for node in reference["node_ids"]:
        if node not in cache:
            if len(cache) >= 64:
                raise ValueError("Use at most 64 distinct source observations in a production view")
            cache[node] = occurrence_reference(store, draft.key, draft.snapshot, node)
        target = {"kind": "observation", "reference": cache[node]}
        edges.append((origin, "supported_by" if claim else "references", target))
    return edges


def _related(clip, tracks):
    """Return temporal candidates only, excluding contacts at half-open boundaries."""
    related = []
    for key, other in tracks:
        if other["start_ms"] < clip["end_ms"] and other["end_ms"] > clip["start_ms"]:
            related.append(key)
    return related


def production_view(store, snapshot_id, production):
    """Validate the entire edit and expose original, asset and output clocks by stable clip ID."""
    required = {"plan", "editorial"}
    if not isinstance(production, dict) or not required <= production.keys() <= required | {"techniques"}:
        raise ValueError("Expected plan, editorial and optional techniques")
    plan, meta = production["plan"], production["editorial"]
    techniques = production.get("techniques", {})
    if not isinstance(meta, dict) or not isinstance(meta.get("clip_ids"), list) or meta.get("checkpoint"):
        raise ValueError("Production is read-only and requires clip_ids")
    result = validate_edit(store, snapshot_id, plan, meta)
    if not result["valid"] or "invalid_clip_ids" in result["editorial"]["problems"]:
        return {"validation": result, "scenes": [], "suggested_links": []}
    ids = meta["clip_ids"]
    if not isinstance(techniques, dict) or techniques.keys() - set(ids):
        raise ValueError("Unknown clip in techniques")
    if len(ids) > 96:
        raise ValueError("Production view limited to 96 clips")
    draft = resolve(store, **meta["scope"])
    tracks = [(key, clip) for key, clip in zip(ids, plan["clips"]) if clip["track"] != "video"]
    scenes, links, cache = [], [], {}
    for key, clip in zip(ids, plan["clips"]):
        ref = clip["reference"]
        original = ref.get("original", False)
        label, claim = _technique(key, techniques.get(key))
        if original and claim is not None:
            raise ValueError("A reference technique requires cited source evidence")
        scene = dict(id=key, track=clip["track"], output_ms=[clip["start_ms"], clip["end_ms"]],
                     reference=None if original else ref, technique=label,
                     basis="original" if original else ("hypothesis" if claim else "reference"),
                     shot_id=clip.get("shot_id"), asset=None)
        if claim is not None:
            scene["claim_id"] = claim
        if "asset_id" in clip:
            scene["asset"] = dict(id=clip["asset_id"], start_ms=clip["asset_start_ms"],
                                  end_ms=clip["asset_end_ms"])
        if clip["track"] == "video":
            scene["overlapping_tracks"] = _related(clip, tracks)
        scenes.append(scene)
        if not original:
            for source, relation, target in _links(store, draft, key, ref, claim, cache):
                if len(links) >= 192:
                    raise ValueError("Production view limited to 192 suggested links")
                links.append(dict(id=f"production-{len(links)}", source=source,
                                  relation=relation, target=target))
    return dict(validation=result, scenes=scenes, suggested_links=links,
                alignment="temporal_only", published=False)
