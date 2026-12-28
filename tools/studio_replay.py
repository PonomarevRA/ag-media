"""Replay a local clip against a disposable AppKit instance and emit a content-free report."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import plistlib
import shutil
import subprocess
import tempfile
from threading import Event, Thread
import time
import urllib.request as web

from tools.studio_evidence import summarize
from tools.studio_replay_checks import BACKENDS, compare_runs, planner_evidence, settings_match, valid_run

ROUTE = ("/api/transcribe-media?lang=ru&speech_lang=default&speakers=1&audio_classifier=auto"
         "&quality=1&visual=1&people_count=1&body=1&gaze=1&geometry=1&rhythm=1&scene=1"
         "&object_sampling=small-detail&object_reconciliation=1&progress=1")
PROFILES = {"auto": {}, "limited": {"VOICE_RESOURCE_PROFILE": "throughput",
                                     "VOICE_CPU_BUDGET": "4", "VOICE_MEMORY_MIB": "6144"}}
RUNS = {"full": "", "force": "&force_stages=scene", "repeat": "", "selected": "&selected_stages=scene"}
HTTP = web.build_opener(web.ProxyHandler({}))


def sample_tree(pid):
    """Sample only the owned host and its live descendants. Shared pages may be counted twice."""
    children, usage = {}, {}
    rows = subprocess.check_output(["/bin/ps", "-ax", "-o", "pid=,ppid=,rss=,%cpu="])
    for row in rows.splitlines():
        child, parent, rss, cpu = row.split()
        children.setdefault(int(parent), []).append(int(child))
        usage[int(child)] = (int(rss), float(cpu))
    active = [pid]
    for parent in active:
        active.extend(children.get(parent, []))
    return (sum(usage[p][0] for p in active if p in usage) / 1024,
            sum(usage[p][1] for p in active if p in usage))


@contextmanager
def monitor(pid):
    """Record a sampled peak and mean rather than claiming a hard process memory cap."""
    done = Event()
    samples = [sample_tree(pid)]

    def watch():
        """Include workers started after the upload."""
        while not done.wait(1):
            samples.append(sample_tree(pid))

    thread = Thread(target=watch)
    thread.start()
    try:
        yield samples
    finally:
        done.set()
        thread.join()


def isolated_env(base, root, profile):
    """
    Copy available calibration and mod selection from base into a disposable root.

    Fresh installs may have neither. Set the resource profile only in the child environment.
    """
    calibration = base / "Acceleration/v1"
    if calibration.is_dir():
        shutil.copytree(calibration, root / "profile")
    else:
        (root / "profile").mkdir()
    (root / "mods").mkdir()
    mods = base / "MediaMods/state.json"
    if mods.is_file():
        shutil.copyfile(mods, root / "mods/state.json")
    env = dict(os.environ, VOICE_DESKTOP_STATUS_FILE=str(root / "native.json"),
               VOICE_MEDIA_MODS_DIR=str(root / "mods"), VOICE_MODELS_DIR=str(base / "Models"),
               VOICE_DEPENDENCIES_DIR=str(base / "Dependencies"), VOICE_TEMP_DIR=str(root / "tmp"),
               AG_MEDIA_PILOT_HOME=str(root / "profile"), AG_MEDIA_SERVICE_ROOT=str(root),
               AG_MEDIA_PILOT_EVENTS=str(root / "events"), AG_MEMORY_BUDGET_DIR=str(root / "reservations"),
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", MLFLOW_DISABLE_AGENT_HINT="1")
    for name in PROFILES["limited"]:
        env.pop(name, None)
    env.update(PROFILES[profile])
    return env


def wait_for_host(process, root, app):
    """Reject a stale status file, an existing desktop host or an external Python runtime."""
    path = root / "native.json"
    for _ in range(500):
        if process.poll() is not None:
            raise RuntimeError("Test Studio exited before becoming ready")
        if path.is_file():
            break
        time.sleep(.2)
    else:
        raise TimeoutError("Studio did not start")
    info = json.loads(path.read_text())
    origin = "http://127.0.0.1:" + str(int(info["port"]))
    if (info["hostPid"] != process.pid or not Path(info["data"]).samefile(root / "data")
            or not Path(info["python"]).resolve().is_relative_to(app) or info["origin"] != origin):
        raise RuntimeError("Unexpected Studio instance")
    with HTTP.open(origin + "/api/desktop-instance", timeout=6) as status:
        if json.load(status)["instanceId"] != info["instanceId"]:
            raise RuntimeError("Desktop instance changed")
    return info


@contextmanager
def desktop(app, root, env):
    """Start and terminate only a child created for this replay."""
    data = root / "data"
    data.mkdir()
    process = subprocess.Popen([app / "Contents/MacOS/AgMediaStudio", "--data", data, "--port", "0"],
                               env=env, cwd=data, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        yield wait_for_host(process, root, app)
    finally:
        if process.poll() is None:
            process.terminate()
        try:
            process.wait(timeout=50)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def submit(origin, raw, mode):
    """Stream the desktop route and require its terminal run to match the agent status."""
    request = web.Request(origin + ROUTE + RUNS[mode], data=raw,
                          headers={"Origin": origin, "Content-Type": "video/mp4", "X-Voice-Studio": "1"})
    start = time.monotonic()
    first = report = None
    with HTTP.open(request, timeout=600) as incoming:
        for line in incoming:
            row = json.loads(line)
            if first is None and row.get("partial"):
                first = round(time.monotonic() - start, 3)
            if row.get("error") or row.get("cancelled"):
                raise RuntimeError("Analysis failed or was cancelled")
            if "result" in row:
                report = row["result"]
    wall = round(time.monotonic() - start, 3)
    if report is None or not report.get("sourceDigest", "").endswith(sha256(raw).hexdigest()):
        raise RuntimeError("Missing result or different source")
    with HTTP.open(origin + "/api/analysis-status", timeout=6) as status:
        live = json.load(status)
    if live["runId"] != report["pipeline"]["runId"] or live["status"] != "done":
        raise RuntimeError("Agent and Studio disagree about completion")
    return report, first, wall


def build_info(app, backend):
    """
    Return the app's release version, known overlay revisions and bundled SDK status.

    Raise ValueError for conflicting identities or a private SDK in a public backend test.
    A release version alone does not establish the original Git revision.
    """
    resources = app / "Contents/Resources"
    marker = resources / "local-build.json"
    local = json.loads(marker.read_text()) if marker.is_file() else {}
    sdk = (resources / "studio/ag_container").exists()
    private_build = sdk or local.get("sdkRevision") or local.get("sdk")
    if backend is not None and private_build:
        raise ValueError("Explicit public backend checks require a bundle without a private SDK")
    version = local.get("baseRelease")
    if not local or backend is not None:
        product = json.loads((resources / "desktop-product.json").read_text())
        info = plistlib.loads((app / "Contents/Info.plist").read_bytes())
        version = product["version"]
        host = (info.get("CFBundleIdentifier"), info.get("CFBundleShortVersionString"))
        if product["appId"] != "ag-media-studio" or host != (product["bundleId"], version):
            raise ValueError("Studio bundle identity mismatch")
    return {"revision": local.get("studioRevision"), "sdk": local.get("sdkRevision"),
            "sdkBundled": sdk, "version": version}


def configure_backend(origin, backend):
    """
    Set the public planner on the verified temporary Studio origin before uploading a clip.

    Raise RuntimeError if Studio replies with a different backend or preference.
    """
    body = json.dumps({"enabled": backend == "open"}).encode()
    request = web.Request(origin + "/api/ag-container", data=body,
                          headers={"Origin": origin, "Content-Type": "application/json", "X-Voice-Studio": "1"})
    with HTTP.open(request, timeout=6) as response:
        if not settings_match(json.load(response), backend):
            raise RuntimeError("Studio did not confirm the requested backend")


def measure_run(info, raw, mode, events, backend, private_report):
    """
    Submit raw media to one verified host and sample its process tree during the requested mode.

    Return evidence from events appended after the host in info is ready. Check the
    selected backend when supplied. CPU percentages sum across cores, and the
    RSS peak is a sampled value in MiB. An optional private_report must be a new file.
    """
    origin = info["origin"]
    offset = events.stat().st_size if events.exists() else 0
    with monitor(info["hostPid"]) as samples:
        report, first, wall = submit(origin, raw, mode)

    rows = []
    if events.exists():
        with events.open("rb") as stream:
            stream.seek(offset)
            rows = [json.loads(line) for line in stream]
    settings = None
    if backend is not None:
        with HTTP.open(origin + "/api/ag-container", timeout=6) as response:
            settings = json.load(response)
    if private_report is not None and mode == "full":
        # Local MCP import requires the transcript. Only its fingerprint may reach stdout.
        fd = os.open(private_report, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "w") as output:
            json.dump(report, output)

    run = summarize(report, rows)
    run.update(planner_evidence(rows, backend, settings))
    run.update(mode=mode, first=first, wall=wall, treePeakMiB=round(max(s[0] for s in samples)),
               sampleCPU=round(sum(s[1] for s in samples) / len(samples)),
               peakCPU=round(max(s[1] for s in samples)), samples=len(samples))
    return run


def measure(app, clip, profile, sequence, base, private_report=None, *, backend=None):
    """
    Run the requested mode sequence on one disposable AppKit host and report content-free evidence.

    Use the clip bytes unchanged, the specified profile and local resources under base. An optional
    private_report receives the raw full run exclusively. An explicit backend requires a
    public planner and records both the workspace preference and actual per-run decisions.
    """
    if backend is not None and backend not in BACKENDS:
        raise ValueError("Unknown public backend")
    build = build_info(app, backend)
    raw = clip.read_bytes()
    result = {"sha256": sha256(raw).hexdigest(), "profile": profile, "limits": PROFILES[profile],
              **build, "backend": backend, "runs": []}
    with tempfile.TemporaryDirectory(prefix="studio-check-") as folder:
        root = Path(folder)
        env = isolated_env(base, root, profile)
        if backend is not None:
            # Use Studio's own workspace switch, unaffected by local development overrides.
            for name in ("AG_CONTAINER_SDK", "AG_MEDIA_GRAPH_BACKEND", "AG_MEDIA_CONTAINER_HOME",
                         "AG_MEDIA_USE_CONTAINER", "AG_MEDIA_PILOT", "AG_MEDIA_DAG", "AG_MEDIA_FLOW_SCHEDULE"):
                env.pop(name, None)
        with desktop(app, root, env) as info:
            if backend is not None:
                configure_backend(info["origin"], backend)
            for mode in sequence:
                run = measure_run(info, raw, mode, root / "events", backend, private_report)
                result["runs"].append(run)
    return result


def main():
    """
    Emit the replay JSON before failing on analysis errors, backend drift or quality changes.

    The full run must exercise an explicitly requested planner. Cache-only reruns can skip it.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app", type=Path)
    parser.add_argument("clip", type=Path)
    parser.add_argument("--profile", choices=PROFILES, default="auto")
    parser.add_argument("--backend", choices=BACKENDS,
                        help="Verify public open or local planning via the disposable workspace")
    parser.add_argument("--sequence", action="store_true", help="Full, force scene, repeat and selected scene")
    parser.add_argument("--base", type=Path, default=Path.home() / "Library/Application Support/Voice Studio")
    parser.add_argument("--private-report", type=Path, help="New private file for a local MCP import")
    parser.add_argument("--compare", type=Path, help="Fail on quality changes for the same clip and sequence")
    options = parser.parse_args()
    sequence = list(RUNS) if options.sequence else ["full"]
    result = measure(options.app.resolve(strict=True), options.clip, options.profile,
                     sequence, options.base, options.private_report, backend=options.backend)
    if options.compare:
        result["comparison"] = compare_runs(json.loads(options.compare.read_text()), result)
    print(json.dumps(result, sort_keys=True))
    if options.compare and not result["comparison"]["passed"]:
        raise SystemExit(1)
    if any(not valid_run(run, options.backend) for run in result["runs"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
