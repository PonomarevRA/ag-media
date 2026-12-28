"""Replay a local clip against a disposable AppKit instance and emit a content-free report."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from threading import Event, Thread
import time
import urllib.request as web

from tools.studio_evidence import differences, summarize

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
    """Copy calibration and mod selection, keeping generated state in the temporary workspace."""
    shutil.copytree(base / "Acceleration/v1", root / "profile")
    (root / "mods").mkdir()
    shutil.copyfile(base / "MediaMods/state.json", root / "mods/state.json")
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


def measure(app, clip, profile, sequence, base, private_report=None):
    """Use the same instance for all requested reruns so warm cache hits remain visible."""
    raw = clip.read_bytes()
    build = json.loads((app / "Contents/Resources/local-build.json").read_text())
    result = {"sha256": sha256(raw).hexdigest(), "profile": profile, "limits": PROFILES[profile],
              "revision": build["studioRevision"], "sdk": build["sdkRevision"], "runs": []}
    with tempfile.TemporaryDirectory(prefix="studio-check-") as folder:
        root = Path(folder)
        env = isolated_env(base, root, profile)
        with desktop(app, root, env) as info:
            offset = 0
            for mode in sequence:
                with monitor(info["hostPid"]) as samples:
                    report, first, wall = submit(info["origin"], raw, mode)
                if private_report is not None and mode == "full":
                    # A local MCP import needs the full transcript. It is never part of stdout.
                    fd = os.open(private_report, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                    with os.fdopen(fd, "w") as output:
                        json.dump(report, output)
                events = root / "events"
                lines = events.read_text().splitlines() if events.exists() else []
                run = summarize(report, [json.loads(line) for line in lines[offset:]])
                offset = len(lines)
                run.update(mode=mode, first=first, wall=wall, treePeakMiB=round(max(s[0] for s in samples)),
                           sampleCPU=round(sum(s[1] for s in samples) / len(samples)), samples=len(samples))
                result["runs"].append(run)
    return result


def main():
    """Keep raw reports and all working data private to each disposable run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app", type=Path)
    parser.add_argument("clip", type=Path)
    parser.add_argument("--profile", choices=PROFILES, default="auto")
    parser.add_argument("--sequence", action="store_true", help="Full, force scene, repeat and selected scene")
    parser.add_argument("--base", type=Path, default=Path.home() / "Library/Application Support/Voice Studio")
    parser.add_argument("--private-report", type=Path, help="New private file for a local MCP import")
    parser.add_argument("--compare", type=Path, help="Previous content-free result for these bytes")
    options = parser.parse_args()
    sequence = list(RUNS) if options.sequence else ["full"]
    result = measure(options.app.resolve(strict=True), options.clip, options.profile,
                     sequence, options.base, options.private_report)
    if options.compare:
        result["comparison"] = differences(json.loads(options.compare.read_text()), result)
    print(json.dumps(result, sort_keys=True))
    if any(run["failed"] for run in result["runs"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
