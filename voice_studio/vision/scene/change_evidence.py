"""Reconcile frame-change observations with the final cuts and targeted OCR."""

from contextlib import nullcontext
import os

from voice_studio.vision import track_ocr

def augment_samples(plan, frames, cuts, native_cuts, shot_starts, changes):
    """
    Add change candidates to plan only after removing the native ordinals at cuts.

    Use frames to map sample indices to ordinals. In reference mode exclude
    events invalidated by extra edits beyond native_cuts. Constrain graphics and
    events to shot_starts in milliseconds, updating changes in place.
    """
    from voice_studio.vision.frame_changes import REFERENCE_SAMPLING, augment_plan, constrain_graphics, reference_cut_guard
    cuts_by_ordinal = {frames[index][0] for index in cuts if 0 <= index < len(frames)}
    kept = [row for row in changes["rows"] if row["sourceFrame"] not in cuts_by_ordinal]
    changes["cutCandidatesRemoved"] = len(changes["rows"]) - len(kept)
    changes["rows"] = kept
    extra_cuts = cuts.difference(native_cuts)
    if changes.get("sampling") == REFERENCE_SAMPLING and extra_cuts:
        changes["rows"], invalid = reference_cut_guard(kept, frames, extra_cuts)
        changes["events"] = [event for event in changes["events"] if event["eventId"] not in invalid]
    changes["graphicRows"] = list(constrain_graphics(changes.get("graphicRows", ()), sorted(shot_starts)))
    if changes.get("events"):
        from voice_studio.vision.frame_change_events import constrain_events
        constrain_events(changes, sorted(shot_starts))
    augment_plan(plan, frames, cuts, changes)
    changes.pop("objectRows", None)


def recognize_changes(detector, samples, frames, folder, interfaces, ocr, recognize):
    """
    Review objects and text in selected regions of the decoded samples in folder.

    Pass interfaces only for assisted frames. Charge recognize to the targeted ocr
    budget when active. Return optional object and region results in that order.
    """
    from voice_studio.vision.frame_change_objects import review_change_objects
    from voice_studio.vision.frame_change_recognition import recognize_change_regions

    assisted = any("changeBands" in sample for sample in samples)
    change_objects = review_change_objects(detector, samples, frames, folder,
                                           interfaces=interfaces if assisted else None)
    change_recognition = None
    if any(sample.get("changeRecognitionRegions") for sample in samples):
        with ocr.targeted() if ocr is not None else nullcontext():
            change_recognition = recognize_change_regions(detector, samples, folder, recognize=recognize)
        if (ocr is None and track_ocr.use_graph()
                and os.getenv("VOICE_SCENE_OCR", "auto") == "auto"):
            from voice_studio.vision.scene.temporal_context import inspect
            change_recognition["temporalContext"] = inspect(samples, folder)
    return change_objects, change_recognition


def attach_changes(result, changes):
    """
    Attach measured regions to changes and expose any partial stages on result.
    """
    if measured := result.pop("frameChangeRecognition", None):
        from voice_studio.vision.frame_change_recognition import attach_change_recognition
        attach_change_recognition(changes, measured)
    result["frameChanges"] = changes
    if changes["status"] != "ok":
        result.setdefault("stages", {})["frame-changes"] = changes["status"]
    objects_status = (result.get("frameChangeObjects") or {}).get("status", "ok")
    if objects_status != "ok":
        result.setdefault("stages", {})["frame-change-objects"] = objects_status
