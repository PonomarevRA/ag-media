"""Explicit, bounded annotations supplied by callers of the local video tools."""

import re


RELATIONS = {"correction": "corrects", "acceptance": "accepts", "rejection": "rejects"}
EVENT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["request_id", "expected_revision", "important", "kind", "role", "source", "text"],
    "properties": {
        "request_id": {"type": "string", "minLength": 1, "maxLength": 128},
        "expected_revision": {"type": "integer", "minimum": 0},
        "important": {"type": "boolean", "const": True},
        "kind": {"type": "string", "enum": ["request", "scene_proposal", "outcome", *RELATIONS]},
        "role": {"type": "string", "enum": ["user", "agent"]},
        "source": {"type": "string", "minLength": 1, "maxLength": 160},
        "text": {"type": "string", "minLength": 1, "maxLength": 600},
        "target_id": {"type": "string", "pattern": "^[a-f0-9]{32}$"},
        "start_ms": {"type": "integer", "minimum": 0},
        "end_ms": {"type": "integer", "minimum": 1},
        "boundaries_ms": {"type": "array", "maxItems": 128, "minItems": 1,
                          "items": {"type": "integer", "minimum": 1}},
    },
}


def check_text(value, name, maximum):
    """Reject blank or oversized labels, including ambiguous whitespace around workspace keys."""
    if (not isinstance(value, str) or not value.strip() or len(value) > maximum
            or "\x00" in value or (name == "workspace" and value != value.strip())):
        raise ValueError(f"Invalid {name}, expected a nonblank string up to {maximum} characters.")


def check_window(start_ms, end_ms, duration_ms):
    """Validate a nonempty half-open interval on the original video clock."""
    if type(start_ms) is not int or type(end_ms) is not int or not 0 <= start_ms < end_ms <= duration_ms:
        raise ValueError("Expected integer milliseconds within the video, start_ms < end_ms.")


def check_event(event, duration_ms):
    """
    Check caller attribution, explicit importance and the shape of one bounded note.

    Only a caller reporting a user decision can approve or reject a proposal.
    Role and source are supplied provenance, never verified identities.
    """
    fields = EVENT_SCHEMA["properties"]
    if not isinstance(event, dict) or set(event) - fields.keys() or set(EVENT_SCHEMA["required"]) - event.keys():
        raise ValueError("Invalid video history fields.")
    if event["important"] is not True:
        raise ValueError("Only explicitly important events may be saved.")
    for name in ("request_id", "source", "text"):
        check_text(event[name], name, fields[name]["maxLength"])
    if type(event["expected_revision"]) is not int or not 0 <= event["expected_revision"] < 2**63:
        raise ValueError("Invalid expected_revision.")
    kind = event["kind"]
    if kind not in fields["kind"]["enum"] or event["role"] not in fields["role"]["enum"]:
        raise ValueError("Invalid kind or role.")
    if kind in ("request", "acceptance", "rejection") and event["role"] != "user":
        raise ValueError("A user source is required for requests and decisions.")
    if kind in RELATIONS or "target_id" in event:
        target = event.get("target_id")
        if not isinstance(target, str) or not re.fullmatch(fields["target_id"]["pattern"], target):
            raise ValueError("A valid target_id is required.")
    if "start_ms" in event or "end_ms" in event:
        check_window(event.get("start_ms"), event.get("end_ms"), duration_ms)
    if "boundaries_ms" in event or kind == "scene_proposal":
        cuts = event.get("boundaries_ms")
        if (kind not in ("scene_proposal", "correction", "outcome") or not isinstance(cuts, list)
                or not 1 <= len(cuts) <= fields["boundaries_ms"]["maxItems"]
                or any(type(cut) is not int or not 0 < cut < duration_ms for cut in cuts)):
            raise ValueError("Expected 1 to 128 internal scene boundaries_ms.")


def event_window(event, target, duration_ms):
    """Inherit the target interval and keep each edit tied to exactly the range it changes."""
    lower, upper = (target["start_ms"], target["end_ms"]) if target else (0, duration_ms)
    start = event.get("start_ms", lower)
    end = event.get("end_ms", upper)
    if start < lower or end > upper:
        raise ValueError("Reply must stay inside its target interval.")
    if event["kind"] in RELATIONS and (start, end) != (lower, upper):
        raise ValueError("A decision or correction must cover the target interval.")
    previous = start
    for boundary in event.get("boundaries_ms", []):
        if not previous < boundary < end:
            raise ValueError("Scene boundaries_ms must increase strictly inside the event interval.")
        previous = boundary
    return start, end


def initial_status(event):
    """Agent corrections need a user decision before they can replace earlier guidance."""
    kind = event["kind"]
    if kind == "scene_proposal" or (kind == "correction" and event["role"] == "agent"):
        return "proposed"
    if kind in ("acceptance", "rejection"):
        return "recorded"
    if kind == "outcome":
        return "reported"
    return "active"
