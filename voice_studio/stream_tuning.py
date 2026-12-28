"""Compare real uploads under the same profile, never rerun a user's work for tuning."""
import json
import os
from threading import Event, Thread
from time import time

from ag_container.stream_budget import strategy
from voice_studio import inference_pilot as pilot
from voice_studio.core.workspace_lock import workspace_lock
from voice_studio.regression_guard import key, save, TTL
from voice_studio.stream_resources import host_root, target_mib, tree_mib


def read_rows(path):
    """Accept a bounded, recent sample window. Profiles never contain code or input paths."""
    try:
        if path.stat().st_size > 131072:
            return {}
        rows = json.loads(path.read_text())
        if isinstance(rows, dict):
            return {name: row for name, row in rows.items() if valid(row)}
    except (ValueError, OSError, RecursionError):
        pass
    return {}


def valid(row):
    """Reject malformed clocks, oversized history, partial records and invalid option names."""
    if not isinstance(row, dict) or type(row.get("stamp")) not in (int, float):
        return False
    if not time() - TTL < row["stamp"] <= time() or not isinstance(row.get("quality"), str):
        return False
    history = row.get("history")
    if not isinstance(history, dict) or len(history) > 4:
        return False
    for name, samples in history.items():
        if name not in ("base", "objects", "ui", "both") or not isinstance(samples, list) or len(samples) > 3:
            return False
        for item in samples:
            if not isinstance(item, list) or len(item) != 2:
                return False
            if not all(type(n) in (int, float) and 0 < n < 86400000 for n in item):
                return False
    excluded = row.get("excluded")
    return isinstance(excluded, list) and all(k in ("objects", "ui", "both") for k in excluded)


def signature(result):
    """Hash actual frame evidence and timed text, excluding workspace-local voice IDs."""
    from voice_studio.graph.media_stage_cache import retain_scene

    scene = result.get("sceneEvidence") or {}
    if (scene.get("status") != "ok" or not scene.get("frames") or not scene.get("stages")
            or not retain_scene({"scene": scene})):
        return None
    speech = [[row.get(k) for k in ("startMs", "endMs", "speaker", "text")]
              for row in result.get("segments", [])]
    return key([scene["frames"], scene.get("shotStartsMs"), speech])


class StreamTrial:
    """One request owns its choice, measurements and the release of the sampling thread."""

    def __init__(self, scope, choices, target):
        """Establish a comparable baseline first. Reconsider the winning arm after expiry."""
        self.directory = pilot.home() / "stream-v1"
        self.path = self.directory / "observations.json"
        switches = {k: v for k, v in os.environ.items() if k.startswith("AG_DAG_")}
        self.name = key([scope, choices, target, switches])
        self.row = read_rows(self.path).get(self.name, {})
        allowed = [item for item in choices if item not in self.row.get("excluded", [])]
        self.option = strategy(self.row.get("history", {}), allowed, target)
        self.peak = 0
        self.applied = set()
        self.stop = Event()
        self.thread = Thread(target=self.sample, name="stream-rss", daemon=True)
        self.thread.start()
        pilot.event("stream_choice", option=self.option, target_mib=target)

    def sample(self):
        """Measure resident memory of the native parent and its descendants."""
        root = host_root()
        while not self.stop.is_set():
            rss = tree_mib(root)
            if not rss:
                # A process can disappear between parent and child lookups.
                self.stop.wait(.05)
                if self.stop.is_set():
                    return
                rss = tree_mib(root)
                if not rss:
                    pilot.event("stream_skip", label="sampler", reason="rss")
                    self.peak = 0
                    return
            self.peak = max(self.peak, rss)
            self.stop.wait(.4)

    def close(self):
        """Stop sampling even if execution failed or the request was cancelled."""
        self.stop.set()
        self.thread.join()

    def finish(self, run, wall, result):
        """Reject incomplete comparisons, stale writers and mismatched observations."""
        self.close()
        expected = {"base": set(), "objects": {"earlyObjects"}, "ui": {"earlyUi"},
                    "both": {"earlyObjects", "earlyUi"}}[self.option]
        if (not self.peak or run.cached or run.partial or run.rejected or "scene" not in run.applied
                or self.applied != expected or not isinstance(result, dict) or not 0 < wall < 86400000):
            pilot.event("stream_skip", label="comparison", reason="incomplete",
                        peak_mib=self.peak, applied=sorted(self.applied), report=isinstance(result, dict))
            return
        try:
            digest = signature(result)
            if digest:
                self.record(digest, wall)
        except (OSError, ValueError, TypeError, AttributeError, RecursionError):
            pilot.event("stream_skip", label="comparison", reason="profile")

    def record(self, digest, wall):
        """Keep three observations per strategy. Quarantine a different frame or text result."""
        self.directory.mkdir(parents=True, exist_ok=True)
        with workspace_lock(self.directory):
            rows = read_rows(self.path)
            if rows.get(self.name, {}) != self.row:
                return
            row = {"quality": digest, "history": {}, "excluded": [], **self.row}
            if digest != row["quality"]:
                if self.option != "base":
                    row["excluded"].append(self.option)
                pilot.event("stream_reject", option=self.option, reason="quality")
            else:
                samples = row["history"].get(self.option, [])
                row["history"][self.option] = (samples + [[wall, self.peak]])[-3:]
                pilot.event("stream_observed", option=self.option, elapsed_ms=wall, peak_mib=self.peak)
            rows[self.name] = dict(row, stamp=time())
            save(self.path, rows)


def begin(trial):
    """Preserve the existing regression guard and all explicit switches."""
    target = target_mib()
    if not target or trial.mode != "auto" or "scene" not in trial.allowed:
        return None
    choices = ["base"]
    if os.getenv("AG_DAG_WINDOWS") == "1":
        choices.append("objects")
    if os.getenv("AG_DAG_UI") == "1":
        choices.append("ui")
    if len(choices) == 3:
        choices = ["base", "both"]
    if len(choices) > 1:
        return StreamTrial(trial.name, choices, target)
    return None
