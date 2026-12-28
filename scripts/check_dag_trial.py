"""Reject changed observations and degraded or cached runs of the desktop pilot."""
import gzip
from hashlib import sha256
import json
import sys
from pathlib import Path


COUNTERS = frozenset(("workerCpuMs", "workerPeakMiB", "workerMs", "elapsedMs", "decodeMs",
                      "earlyScanMs", "interfaceScrollMs", "interfaceMs", "ocrMs", "objectMs",
                      "objectAppearanceMs", "cameraMotionMs", "pythonWorkerCpuMs", "pythonWorkerPeakMiB"))
REQUIRED = ("sourceDigest", "segments", "speechTurns", "sceneEvidence", "videoEvidence", "frameGeometry",
            "visualRhythm", "objectReconciliationEvidence", "audioLayers", "voiceProfiles")
FRAME_FIELDS = ("timeMs", "sourceFrame", "shot", "objects", "text", "interfaces")


def comparable(report):
    """Map only workspace-specific voice IDs, retaining every timed observation."""
    rows = report["voiceProfiles"].get("profiles", [])
    ids = {row["id"]: "voice-" + str(row["number"]) for row in rows}
    if len(set(ids.values())) != len(rows):
        raise ValueError("Ambiguous voice links")

    def normalize(value):
        """Ignore resource readings while retaining timestamps and confidence."""
        if isinstance(value, dict):
            return {key: normalize(item) for key, item in value.items() if key not in COUNTERS}
        if isinstance(value, list):
            return [normalize(item) for item in value]
        if isinstance(value, str):
            return ids.get(value, value)
        return value

    result = normalize(report)
    result.pop("pipeline", None)
    audit = result.get("dialogueAudit", {})
    audit.pop("cacheKey", None)
    audit.get("inputHashes", {}).pop("report", None)
    return result


def load_run(directory):
    """Check the actual AppKit response independently of the run's printed summary."""
    with gzip.open(directory / "report.json.gz") as stream:
        report = json.load(stream)
    stages = report["pipeline"]["stages"]
    complete = len(stages) == 18 and len({s["stage"] for s in stages}) == 18
    for stage in stages:
        if stage["state"] != "done" or stage.get("cacheHit") or stage.get("reused"):
            complete = False
    scene = report["sceneEvidence"]
    states = [*scene["stages"].values(), *scene.get("interfaceOcrStatuses", {}).values()]
    good = (all(key in report for key in REQUIRED) and scene["status"] == "ok"
            and bool(scene["frames"]) and all(v == "ok" for v in states))
    return comparable(report), bool(complete and good)


def code_changes(expected, actual, trial):
    """Track expected built-in source hashes separately from settings and analysis output."""
    manifest = trial.with_name(trial.name + ".files") / "sources.json"
    if not manifest.is_file():
        return []
    staged = json.loads(manifest.read_text())
    catalog = Path(__file__).resolve().parents[1] / "voice_studio/builtin_mods/catalog.yaml"
    providers = {}
    for model in json.loads(catalog.read_text())["models"]:
        path = "voice_studio/" + model.get("entrypoint", "").partition(":")[0]
        if path in staged and sha256((manifest.parent / path).read_bytes()).hexdigest() == staged[path]:
            providers["builtin." + model["id"]] = path
    changed = []
    for before, after in zip(expected.get("modProvenance", []), actual.get("modProvenance", [])):
        name = after["modId"]
        if (name in providers and name == before["modId"] and before["origin"] == after["origin"] == "builtin"
                and before["fingerprint"] != after["fingerprint"]):
            changed.append(name)
            before.pop("fingerprint")
            after.pop("fingerprint")
    return changed


def check(reference, trial):
    """Return a diff without copying text, voice IDs or filenames into diagnostics."""
    expected, ref_ok = load_run(reference)
    actual, ok = load_run(trial)
    hashes = code_changes(expected, actual, trial)
    fields = expected.keys() | actual.keys()
    changed = sorted(k for k in fields if k not in expected or k not in actual or actual[k] != expected[k])
    frames = expected["sceneEvidence"]["frames"]
    samples = actual["sceneEvidence"]["frames"]
    delta = {k: sum(a.get(k) != b.get(k) for a, b in zip(frames, samples)) for k in FRAME_FIELDS}
    same_route = (reference / "route.txt").read_bytes() == (trial / "route.txt").read_bytes()
    return {"passed": ref_ok and ok and not changed and same_route, "referenceHealthy": ref_ok,
            "complete": ok, "sameRoute": same_route, "fields": len(fields), "changedBuiltinCode": hashes, "different": changed,
            "frameDiff": delta, "frames": len(samples), "ocrRows": sum(len(x["text"]) for x in samples)}


if __name__ == "__main__":
    comparison = check(Path(sys.argv[1]), Path(sys.argv[2]))
    print(json.dumps(comparison))
    sys.exit(0 if comparison["passed"] else 1)
