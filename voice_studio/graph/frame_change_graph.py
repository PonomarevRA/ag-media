"""Expose geometric change witnesses as first-class source-clock graph nodes."""

from math import isfinite

from voice_studio.vision.image_status import REPAIR_KEYS, ocr_status

from voice_studio.vision.frame_change_events import REFERENCE_BASIS
from voice_studio.vision.frame_changes import BASIS, GRAPHIC_BASIS
from voice_studio.vision.frame_change_pulses import MAX_PULSE_MS, PULSE_BASIS, TRANSITION_BASIS


def change_rows(scene, key="rows"):
    """Read one short-video scan or the list of already aligned partition witnesses."""
    layer = scene.get("frameChanges") or {}
    rows = layer.get(key) if isinstance(layer, dict) else None
    return rows if isinstance(rows, list) else []


def shift_change_rows(scene, start, end, key="rows"):
    """Move a window's measurements to source time without altering cached inputs."""
    for row in change_rows(scene, key):
        left = start + row["startMs"]
        right = min(end, start + row["endMs"])
        if start <= left < right:
            regions = []
            for region in row["regions"]:
                reading = region.get("recognition")
                if (isinstance(reading, dict) and type(reading.get("sampleTimeMs")) is int
                        and type(reading.get("verifiedUntilMs")) is int):
                    reading = {**reading, "sampleTimeMs": start + reading["sampleTimeMs"],
                               "verifiedUntilMs": min(end, start + reading["verifiedUntilMs"])}
                    region = {**region, "recognition": reading}
                regions.append(region)
            aligned = {**row, "startMs": left, "endMs": right, "regions": regions}
            if isinstance(row.get("eventWitnesses"), list):
                aligned["eventWitnesses"] = align_event_witnesses(row["eventWitnesses"], start, end)
            yield aligned


def align_event_witnesses(witnesses, start, end):
    """Namespace event IDs by partition and keep their bounds on the source clock."""
    aligned = []
    for item in witnesses:
        if not isinstance(item, dict) or not isinstance(item.get("eventId"), str):
            continue
        left, right = item.get("eventStartMs"), item.get("eventEndMs")
        if type(left) is int and type(right) is int and 0 <= left < min(right, end - start):
            aligned.append({**item, "eventId": f"{start}:{item['eventId']}",
                            "eventStartMs": start + left, "eventEndMs": min(end, start + right)})
    return aligned


def change_coverage(scene):
    """Summarize scan and supplemental detector work without copying the witnesses."""
    report = scene.get("frameChanges")
    if not isinstance(report, dict):
        return {}
    allowed = ("status", "mode", "basis", "framesCompared", "globalFrames", "omittedFrames",
               "cutCandidatesRemoved", "elapsedMs", "adaptiveThreshold", "compensateCamera", "compensatedFrames", "sampling",
               "colorObjectCandidates", "colorObjectChecks", "droppedPulseRegions", "pulseRegions",
               "transitionRegions", "droppedTransitionRegions")
    fields = {key: report[key] for key in allowed if type(report.get(key)) in (str, int, bool)}
    events = report.get("events")
    if isinstance(events, list):
        fields["events"] = len(events)
    elif type(events) is int:
        fields["events"] = events
    if isinstance(pilot := scene.get("ocrPilot", report.get("ocrPilot")), dict):
        keys = ("limit", "targetedReserve", "requested", "dispatched", "reused", "dropped", "batches", "engineCalls", "ocrMs")
        fields["ocrPilot"] = {key: pilot[key] for key in keys if type(pilot.get(key)) is int}
    measurements = {
        "stableReference": ("strongTiles", "confirmedWeakTiles"),
        "interfaceStateOcr": ("status", "ocrCrops", "stableCrops", "changedCrops", "recognized", "elapsedMs"),
        "smallUiControls": ("status", "frames", "added", "elapsedMs"),
        "objectTracking": ("status", "continued", "cameraContinued", "cameraPairs", "densePairs", "elapsedMs"),
    }
    for name, keys in measurements.items():
        if isinstance(stats := scene.get(name, report.get(name)), dict):
            fields[name] = {key: stats[key] for key in keys if type(stats.get(key)) in (int, str)}
    if "graphicRows" in report:
        fields["graphicCandidates"] = len(change_rows(scene, "graphicRows"))
    if isinstance(objects := scene.get("frameChangeObjects", report.get("objectChecks")), dict):
        fields["objectChecks"] = {key: objects[key] for key in ("status", "frames", "added", "modelRuns", "elapsedMs", "skippedFrames")
                                  if type(objects.get(key)) in (str, int)}
    if isinstance(recognition := report.get("recognition"), dict):
        fields["recognition"] = {key: recognition[key] for key in ("candidatesChecked", "reviewedRegions", "ocrCrops", "detectorRuns", "elapsedMs")
                                 if type(recognition.get(key)) is int}
        if isinstance(priority := recognition.get("priority"), dict):
            keys = ("limit", "requested", "dispatched", "reused", "dropped", "detectorRuns", "adaptiveCrops", "ocrMs")
            fields["recognition"]["priority"] = {key: priority[key] for key in keys if type(priority.get(key)) is int}
        if isinstance(statuses := recognition.get("ocr"), dict):
            ocr = {key: statuses[key] for key in ("apple-vision", *REPAIR_KEYS, "status")
                   if isinstance(statuses.get(key), str)}
            if not complete_crop_ocr(statuses) and complete_crop_ocr(ocr):
                ocr["status"] = "partial"
            fields["recognition"]["ocr"] = ocr
    return fields


def complete_crop_ocr(statuses):
    """Treat a complete repair as a valid result after partial native OCR."""
    repaired = statuses.get("apple-vision") == "partial" and ocr_status(statuses) == "ok"
    return all(status == "ok" or (name == "apple-vision" and repaired) for name, status in statuses.items())


def pilot_ocr_incomplete(scene):
    """Keep actual targeted OCR failures distinct from a configured crop budget."""
    if not scene.get("ocrPilot"):
        return False
    changes = scene.get("frameChanges") or {}
    recognition = changes.get("recognition") or {}
    statuses = recognition.get("ocr") or {}
    return not complete_crop_ocr(statuses)


def scene_ocr_coverage_reason(scene):
    """Name why a pilot scene did not complete all requested recognition."""
    pilot = scene.get("ocrPilot") or {}
    if isinstance(pilot, dict) and type(dropped := pilot.get("dropped")) is int and dropped > 0:
        return "ocr-budget"
    if pilot_ocr_incomplete(scene):
        return "targeted-ocr"
    return None


def recognition_rows(value, label_key, box_coordinates):
    """Keep bounded readings with exact-frame normalized boxes from a reviewed crop."""
    rows = []
    if not isinstance(value, list):
        return rows
    for item in value[:6 if label_key == "text" else 3]:
        if not isinstance(item, dict) or not (box := box_coordinates(item.get("box"))):
            continue
        label = item.get(label_key)
        if not isinstance(label, str) or not label.strip():
            continue
        row = {label_key: label.strip()[:160], "box": box}
        if label_key == "label":
            score = item.get("score")
            if type(score) not in (int, float) or not 0 <= score <= 1:
                continue
            row["score"] = score
        rows.append(row)
    return rows


def pulse_evidence(region):
    """Expose only bounded geometric evidence, separate from recognition confidence."""
    frames = region.get("pulseFrames")
    duration = region.get("pulseDurationMs")
    score = region.get("pulseScore")
    before, after = region.get("beforeSourceFrame"), region.get("returnSourceFrame")
    if (type(frames) is int and frames in (1, 2)
            and type(duration) is int and 0 < duration <= MAX_PULSE_MS
            and type(score) in (float, int) and 0 <= score <= 1
            and type(before) is int and type(after) is int and 0 <= before < after):
        return {"detectionBasis": PULSE_BASIS, "pulseScore": score, "pulseFrames": frames,
                "pulseDurationMs": duration, "beforeSourceFrame": before, "returnSourceFrame": after}
    return {}


def transition_evidence(region):
    """A changed glyph is a local measurement, with no claim of a return."""
    frames = region.get("changeFrames")
    score = region.get("changeScore")
    duration = region.get("changeDurationMs")
    before, after = region.get("beforeSourceFrame"), region.get("nextSourceFrame")
    if (type(frames) is int and frames in (1, 2)
            and type(score) in (float, int) and 0 <= score <= 1
            and type(duration) is int and 0 < duration <= MAX_PULSE_MS
            and type(before) is int and type(after) is int and 0 <= before < after):
        return {"detectionBasis": TRANSITION_BASIS, "changeScore": score, "changeFrames": frames,
                "changeDurationMs": duration, "beforeSourceFrame": before, "nextSourceFrame": after}
    return {}


def valid_region(region, box_coordinates, basis):
    """Accept only a normalized box with a positive count measured on the analysis raster."""
    if not isinstance(region, dict) or not (box := box_coordinates(region.get("box"))):
        return None
    count = region.get("changedPixels")
    if type(count) is not int or not 0 < count <= 320 * 320:
        return None
    result = {"box": box, "changedPixels": count, "basis": basis}
    if basis == BASIS and region.get("detectionBasis") == PULSE_BASIS:
        result.update(pulse_evidence(region))
    if basis == BASIS and region.get("detectionBasis") == TRANSITION_BASIS:
        result.update(transition_evidence(region))
    if region.get("detectionBasis") == REFERENCE_BASIS:
        result["detectionBasis"] = REFERENCE_BASIS
        focus = region.get("sharpness")
        if type(focus) in (int, float) and isfinite(focus) and focus >= 0:
            result["sharpness"] = focus
    if isinstance(reading := region.get("recognition"), dict):
        objects = recognition_rows(reading.get("objects"), "label", box_coordinates)
        text = recognition_rows(reading.get("text"), "text", box_coordinates)
        result["recognition"] = {"status": "recognized" if objects or text else "unclassified",
                                 "objects": objects, "text": text}
        if "cropBox" in reading and (crop := box_coordinates(reading["cropBox"])):
            result["recognition"]["cropBox"] = crop
    return result


def add_frame_changes(graph, scene, track, box_coordinates):
    """Add timed region witnesses with links to their measured frame, shot and track."""
    add_change_rows(graph, change_rows(scene), track, box_coordinates, BASIS)
    add_change_rows(graph, change_rows(scene, "graphicRows"), track, box_coordinates, GRAPHIC_BASIS)


def add_change_rows(graph, rows, track, box_coordinates, basis):
    """Attach candidates with independent IDs even when multiple graphics begin in one frame."""
    for ordinal, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        start, end = row.get("startMs"), row.get("endMs")
        regions = row.get("regions")
        if (type(start) is not int or type(end) is not int or not 0 <= start < min(end, graph.duration)
                or not isinstance(regions, list)):
            continue
        end = min(end, graph.duration)
        shots = list(graph.intersecting_shots(start, end))
        if len(shots) > 1:
            continue
        for index, region in enumerate(regions[:4]):
            evidence = valid_region(region, box_coordinates, basis)
            if evidence is None:
                continue
            if row.get("supplemental") is True:
                evidence["supplemental"] = True
            node = (f"frame_change:graphic:{start}:{ordinal}:{index}" if basis == GRAPHIC_BASIS
                    else f"frame_change:{start}:{index}")
            label = graph.names["graphic_change" if basis == GRAPHIC_BASIS else "frame_change"]
            sample_frame = None
            if recognition := evidence.get("recognition"):
                raw = region["recognition"]
                sample, verified = raw.get("sampleTimeMs"), raw.get("verifiedUntilMs")
                if type(sample) is int and type(verified) is int and start <= sample < verified <= graph.duration:
                    recognition.update(sampleTimeMs=sample, verifiedUntilMs=verified)
                    if (raw.get("evidenceBasis") == "transient-frame"
                            and raw.get("eventRole") in ("onset", "peak") and sample == start and verified <= end):
                        recognition.update(evidenceBasis="transient-frame", eventRole=raw["eventRole"])
                    sample_frame = graph.frame(sample, "frame-change-crop")
            graph.node(node, "frame_change", label, (start, end), evidence)
            if sample_frame:
                graph.connect(node, "recognition_from_frame", sample_frame)
            graph.connect(node, "at_frame", graph.frame(start, basis))
            if track:
                graph.connect(node, "on_track", track)
            if shots:
                graph.connect(node, "in_shot", shots[0])
