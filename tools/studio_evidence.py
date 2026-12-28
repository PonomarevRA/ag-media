"""Content-free, time-aligned fingerprints for local Studio benchmark comparisons."""

from hashlib import sha256
import json

COST_FIELDS = {"workerCpuMs", "workerPeakMiB", "workerMs", "elapsedMs", "decodeMs", "earlyScanMs",
               "interfaceScrollMs", "interfaceMs", "ocrMs", "objectMs", "objectAppearanceMs",
               "cameraMotionMs", "pythonWorkerCpuMs", "pythonWorkerPeakMiB"}
LAYERS = ("durationMs", "language", "segments", "text", "srt", "speechTurns", "speechOverlaps",
          "speakerCount", "speakerReview", "dialoguePauses", "audioLayers", "videoEvidence",
          "objectTimeline", "objectProfiles", "ocrTranscriptChecks", "frameGeometry", "visualRhythm",
          "recognitionFallback", "recognitionWarning", "recognitionModel", "objectReconciliationEvidence",
          "sceneEvidence", "voiceProfiles", "speakerProfileIndex", "speakerScope", "corrections",
          "audioSpeakerCount", "languageMode", "soundAnalysisStatus", "soundClassifier", "audioEnvelope",
          "audioSpectrogram", "shotColors", "recognitionProvider", "recognitionRecovery", "asrRecovery",
          "contextVersion", "objectReconciliationEnabled", "modPipeline")
FRAME_FIELDS = ("sourceFrame", "shot", "text", "objects", "objectChecked", "panelChecked", "depth",
                "interfaces", "depthMeasured", "depthPairs")


def stable(value, voices):
    """Exclude execution counters and map only complete per-workspace profile IDs."""
    if isinstance(value, dict):
        return {key: stable(item, voices) for key, item in value.items() if key not in COST_FIELDS}
    if isinstance(value, list):
        return [stable(item, voices) for item in value]
    if isinstance(value, str):
        return voices.get(value, value)
    return value


def fingerprint(value, voices):
    """Retain timestamps, coordinates, repeated observations and list order."""
    data = json.dumps(stable(value, voices), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(data.encode()).hexdigest()


def audit_content(audit):
    """Omit cache identifiers derived from workspace IDs, retaining decisions and independent inputs."""
    if not isinstance(audit, dict):
        return audit
    content = audit.copy()
    content.pop("cacheKey", None)
    inputs = content.get("inputHashes")
    if isinstance(inputs, dict):
        content["inputHashes"] = {key: value for key, value in inputs.items() if key != "report"}
    return content


def evidence(report):
    """Avoid equating an absent layer with a present but empty measurement."""
    profiles = report.get("voiceProfiles", {}).get("profiles", [])
    voices = {p["id"]: f"voice-{p['number']}" for p in profiles}
    if len(set(voices.values())) != len(profiles):
        raise ValueError("Ambiguous voice profile numbering")
    hashes = {key: fingerprint(report[key], voices) for key in LAYERS if key in report}
    if "dialogueAudit" in report:
        hashes["dialogueAudit"] = fingerprint(audit_content(report["dialogueAudit"]), voices)
    if "sceneEvidence" in report:
        frames = report["sceneEvidence"].get("frames", [])
        for key in FRAME_FIELDS:
            entries = [(f["timeMs"], key in f, f.get(key)) for f in frames]
            hashes["frames." + key] = fingerprint(entries, voices)
    return hashes


def summarize(report, events):
    """Distinguish measured coverage, fallback, cache hits and failed stage diagnostics."""
    pipeline = report["pipeline"]
    stages = pipeline["stages"]
    scene = report.get("sceneEvidence", {})
    frames = scene.get("frames", [])
    routes = []
    for row in events:
        if row["event"] in {"whisper_selected", "whisper_threads", "nanodet_batch", "scene_ocr_bundle", "ocr_pool",
                            "graph_service", "runtime_decision", "cpu_gate"}:
            routes.append({k: row[k] for k in ("event", "model", "backend", "workers", "threads", "cold",
                          "configured", "requested", "capacity",
                          "tensor_width", "tensor_calls", "failed", "failures", "budget_mib",
                          "stage", "queue_ms", "compute_ms") if k in row})
    return {"stages": {s["stage"]: s["state"] for s in stages},
            "failed": [s["stage"] for s in stages if s["state"] in {"failed", "cancelled"}],
            "total": pipeline["elapsedMs"] / 1000, "workers": scene.get("stages", {}),
            "hits": [s["stage"] for s in stages if s.get("cacheHit") or s.get("reused")],
            "phrases": len(report.get("segments", [])), "speakers": report.get("speakerCount"),
            "frames": len(frames), "ocr": sum(len(f.get("text", ())) for f in frames),
            "model": report.get("recognitionModel"), "routes": routes, "evidence": evidence(report)}


def differences(control, candidate):
    """Compare the same clip only. Missing fields and changes in worker status remain visible."""
    if control["sha256"] != candidate["sha256"]:
        raise ValueError("Different source files")
    first, second = control["runs"][0], candidate["runs"][0]
    left, right = first["evidence"], second["evidence"]
    changed = [key for key in sorted(left.keys() | right.keys()) if left.get(key) != right.get(key)]
    return {"changed": changed, "stagesMatch": first["stages"] == second["stages"],
            "workersMatch": first["workers"] == second["workers"],
            "wallDelta": round(second["wall"] - first["wall"], 3),
            "rssDeltaMiB": second["treePeakMiB"] - first["treePeakMiB"]}
