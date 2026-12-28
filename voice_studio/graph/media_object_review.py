"""Cache the optional final identity review independently from scene detection."""

from copy import deepcopy
import os
from voice_studio.core.media_event_bus import run_enrichment
from voice_studio.core.analysis_stages import stage


DERIVED = ("objectPartMatches", "objectForegroundMatches", "objectEdgeProfile", "vehicleBodyColor")


def review_input(scene, isolated):
    """Select only source timestamps and ordered object measurements for the crop worker.

    The owner already scopes the cache to a source digest and model revision.
    Keep empty frames because the worker uses their positions when sampling.
    """
    if isolated:
        raw = {"frames": [{"timeMs": row["timeMs"], "objects": deepcopy(row.get("objects", []))}
                          for row in scene.get("frames", [])]}
    else:
        raw = deepcopy(scene)
        raw.pop("ambiguousVehicleBoxes", None)
    for frame in raw.get("frames", []):
        for item in frame.get("objects", []):
            for field in DERIVED:
                item.pop(field, None)
    return raw


def attach_review(scene, measured):
    """Overlay only object diagnostics onto current frames, preserving the current OCR and UI."""
    rows = scene.get("frames", [])
    reviewed = measured.get("frames", [])
    if len(rows) != len(reviewed):
        raise ValueError("Misaligned object review")
    output = []
    for current, saved in zip(rows, reviewed):
        if current["timeMs"] != saved["timeMs"] or len(current.get("objects", [])) != len(saved["objects"]):
            raise ValueError("Misaligned object review frame")
        output.append({**current, "objects": saved["objects"]} if "objects" in current else current)
    result = {**scene, "frames": output}
    result.pop("ambiguousVehicleBoxes", None)
    return result


def measure_review(source, cache, raw, isolated, emit):
    """Keep selection, validation, worker status and cache writes on the owner thread."""
    def compute():
        """Run bounded measured-crop matching, without restarting a scene worker."""
        from voice_studio.vision.object_reconciliation import prepare_object_reconciliation
        with stage(emit, "object-review") as progress:
            reviewed = run_enrichment(lambda: prepare_object_reconciliation(source, {"sceneEvidence": raw}))
            status = (reviewed.get("objectReconciliationEvidence") or {}).get("status")
            if status not in ("measured", "no-evidence"):
                progress["state"] = "failed"
        return {key: reviewed[key] for key in ("sceneEvidence", "objectReconciliationEvidence") if key in reviewed}

    settings = {"vehicleBodyColorVersion": 1, "foregroundDiagnosticsVersion": 1, "edgeProfileVersion": 1}
    if isolated:
        settings["objectInputs"] = 1

    def complete(value):
        """Reject an unavailable worker before result publication."""
        status = (value.get("objectReconciliationEvidence") or {}).get("status")
        return isinstance(value.get("sceneEvidence"), dict) and status in ("measured", "no-evidence")

    return cache.run("object_review", settings, raw, compute, complete, emit=emit)


def can_overlap_review(cache):
    """Only overlap full pilot runs with spare capacity and an independent crop projection."""
    if (os.getenv("AG_DAG_REVIEW_OVERLAP") != "1" or os.getenv("AG_DAG_PARTIAL") != "1"
            or os.getenv("VOICE_VIDEO_PARALLEL", "1") != "1" or cache.selection.selective
            or "object_review" in cache.manifest["layers"]):
        return False
    from voice_studio.model_manager import MANAGER
    from voice_studio.stream_resources import target_mib
    if target_mib() < 4096:
        return False
    budget = MANAGER.plan()
    return budget.overlap and budget.threads >= 10 and budget.resident_mib >= 4096


def review_objects(source, report, cache, *, emit, prepared=None):
    """Apply measured evidence only after rechecking the final ordered crop inputs."""
    scene = report.get("sceneEvidence")
    scene_state = (report.get("analysisStages", {}).get("scene") or {}).get("state")
    if not isinstance(scene, dict) or scene_state in ("pending", "invalidated", "failed"):
        cache.selection.mark("object_review", "pending")
        return report
    isolated = os.getenv("AG_DAG_PARTIAL") == "1"
    raw = review_input(scene, isolated)
    if prepared is not None and isolated and prepared[0] == raw:
        result = prepared[1]
    else:
        result = measure_review(source, cache, raw, isolated, emit)
    if isolated and "sceneEvidence" in result:
        from voice_studio.inference_pilot import event
        result = {**result, "sceneEvidence": attach_review(scene, result["sceneEvidence"])}
        layer = cache.revolver.counts["layers"]["object_review"]
        event("dag_object_review", frames=len(raw["frames"]), reused=layer["reused"], elapsed_ms=layer["elapsedMs"])
    report.update(result)
    status = (result.get("objectReconciliationEvidence") or {}).get("status")
    if status in ("measured", "no-evidence"):
        report["objectReconciliationEnabled"] = True
        from voice_studio.graph.media_graph_model import object_layers
        report.update(object_layers(report))
    return report
