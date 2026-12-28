"""Check planner execution separately from content quality for disposable Studio replays."""

from tools.studio_evidence import differences

BACKENDS = {"open": {"ag-container-open", "ag-container-open-cache"}, "local": {"local"}}
PHASE_FIELDS = ("phase", "backend", "parallel", "elapsed_us", "threads", "memory")


def settings_match(settings, backend):
    """
    Check the settings API response against the requested public backend.

    Require a real boolean so a missing preference or numeric zero cannot confirm an opt-out.
    """
    return settings.get("enabled") is (backend == "open") and settings.get("backend") == backend


def planner_evidence(events, backend, settings):
    """
    Report the ordered graph decisions and verify an explicit backend against its final settings.

    Keep budget rejections visible. They make no planner call, so a budget-only or cached
    media rerun has no proof of execution. A single different planner invalidates the run.
    """
    phases = []
    observed = set()
    for row in events:
        if row["event"] != "graph_phase":
            continue
        phases.append({key: row[key] for key in PHASE_FIELDS if key in row})
        # Budget rejection happens in Studio before it hands a graph to the planner.
        if row.get("backend") != "budget":
            observed.add(row.get("backend"))
    result = {"graphPhases": phases}
    if backend is not None:
        verified = None
        if not settings_match(settings, backend):
            verified = False
        elif observed:
            verified = observed <= BACKENDS[backend]
        result["settings"] = {"enabled": settings.get("enabled"), "backend": settings.get("backend")}
        result["backendVerified"] = verified
    return result


def valid_run(run, backend):
    """
    Reject failed analysis and unverified full runs in either half of a comparison.

    Older results have no requested backend. A rerun may reuse media without scheduling.
    """
    if run["failed"] or not run["evidence"]:
        return False
    if backend is None:
        return True
    if run["mode"] == "full":
        return run.get("backendVerified") is True
    return run.get("backendVerified") is not False


def compare_runs(control, candidate):
    """
    Compare every run in order, retaining the original first-run time and RSS deltas.

    Raise ValueError for different source bytes, empty results or mismatched mode sequences.
    Performance, cache hits and the chosen planner can differ without changing the analysis.
    """
    digest = control["sha256"]
    if digest != candidate["sha256"]:
        raise ValueError("Different source files")
    before, after = control["runs"], candidate["runs"]
    if not before or [run["mode"] for run in before] != [run["mode"] for run in after]:
        raise ValueError("Expected the same nonempty replay sequence")

    runs = []
    changed = set()
    for left, right in zip(before, after, strict=True):
        pair = differences({"sha256": digest, "runs": [left]}, {"sha256": digest, "runs": [right]})
        changed.update(pair["changed"])
        pair["mode"] = right["mode"]
        fields = left["evidence"].keys() | right["evidence"].keys()
        pair["totalFields"] = len(fields)
        pair["matchedFields"] = len(fields) - len(pair["changed"])
        pair["cpuDelta"] = right["sampleCPU"] - left["sampleCPU"]
        pair["controlFailed"] = left["failed"]
        pair["candidateFailed"] = right["failed"]
        pair["controlValid"] = valid_run(left, control.get("backend"))
        pair["candidateValid"] = valid_run(right, candidate.get("backend"))
        content_match = bool(left["evidence"]) and not pair["changed"]
        status_match = pair["stagesMatch"] and pair["workersMatch"]
        failed = left["failed"] or right["failed"]
        pair["qualityMatch"] = content_match and status_match and not failed
        runs.append(pair)
    accepted = all(run["qualityMatch"] and run["controlValid"] and run["candidateValid"] for run in runs)
    return {"passed": accepted, "changed": sorted(changed), "stagesMatch": all(run["stagesMatch"] for run in runs),
            "workersMatch": all(run["workersMatch"] for run in runs),
            "qualityMatch": all(run["qualityMatch"] for run in runs),
            "wallDelta": runs[0]["wallDelta"], "rssDeltaMiB": runs[0]["rssDeltaMiB"], "runs": runs}
