"""Learn only from uncached, comparable runs on this machine. Never replay a user's job."""
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile
from threading import Lock
from time import time

from voice_studio import inference_pilot as pilot

_LOCK = Lock()
TTL = 86400
LIMIT = 64
FEATURES = {"scene", "frames", "wide"}


def key(values):
    """Persist a compact fingerprint, not the source name, digest, or user settings."""
    return hashlib.sha256(json.dumps(values, sort_keys=True, default=str).encode()).hexdigest()


def options_key(language, options):
    """Exclude callbacks and include all analysis switches known to affect work."""
    selected = {k:v for k,v in options.items() if k not in ("publish","publish_mosaic","emit")}
    overrides = {k:v for k,v in os.environ.items() if k.startswith("AG_MEDIA_")
                 and k not in {"AG_MEDIA_RUNTIME_MODE","AG_MEDIA_PILOT_EVENTS","AG_MEDIA_PILOT_HOME"}}
    return key([language, selected, overrides])


def history(path):
    """Discard expired, truncated or malformed state rather than failing an upload."""
    try:
        if path.stat().st_size > 128 * 1024:
            return {}
        data = json.loads(path.read_text())
        if not isinstance(data, dict):
            return {}
        return {k:v for k,v in data.items() if valid(v)}
    except (OSError, ValueError, RecursionError):
        return {}


def valid(row):
    """Accept bounded numeric observations only, including a valid machine-local timestamp."""
    if not isinstance(row,dict) or type(row.get("stamp")) not in (int,float):
        return False
    now = time()
    if not now - TTL < row["stamp"] <= now:
        return False
    for group in ("candidate","control"):
        values = row.get(group)
        if not isinstance(values,list) or len(values)>4:
            return False
        if not all(type(x) in (float,int) and 0 < x < 86400000 for x in values):
            return False
    combo = row.get("combo", [])
    if not isinstance(combo, list) or not all(isinstance(x, str) and x in FEATURES for x in combo):
        return False
    blocked = row.get("blocked")
    return isinstance(blocked,list) and all(isinstance(x,str) and x in FEATURES for x in blocked)


def save(path, data):
    """Replace the small private state file atomically and bound its lifetime and size."""
    rows = sorted(data.items(), key=lambda item:item[1]["stamp"], reverse=True)[:LIMIT]
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w",dir=path.parent,delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(dict(rows),f,allow_nan=False)
            f.close()
            os.replace(tmp,path)
        finally:
            tmp.unlink(missing_ok=True)


def decide(row):
    """Alternate single uploads ABBA, then refresh controls every fourth measured pass."""
    trial = row.get("candidate",[])
    control = row.get("control",[])
    if not trial:
        return "candidate"
    if len(control) < 2:
        return "control"
    if len(trial) < 2:
        return "candidate"
    return "control" if len(trial) == 4 else "candidate"


def update(row, group, milliseconds, applied, rejected):
    """Quarantine proven failures or a combination with two sustained end-to-end slowdowns."""
    blocked = set(row.get("blocked", []))
    blocked.update(rejected)
    values = {k:list(row.get(k,[])) for k in ("candidate","control")}
    # Never attribute two slow trials to different sets of optimizations.
    combo = sorted(applied) if group == "candidate" else row.get("combo", [])
    if group == "candidate" and combo != row.get("combo", []):
        values["candidate"] = []
    if not rejected and (applied or group == "control"):
        values[group].append(milliseconds)
        if group == "control" and len(values["candidate"]) >= 4:
            values["candidate"] = values["candidate"][-1:]
        trial, control = values["candidate"], values["control"]
        if len(trial)>=2 and len(control)>=2:
            base = median(control[-2:])
            if min(trial[-2:]) > base + max(500,base*0.10):
                blocked.update(applied)
    if blocked != set(row.get("blocked",[])):
        values = {"candidate":[], "control":[]}
    return dict(stamp=time(), candidate=values["candidate"][-4:], control=values["control"][-4:],
                blocked=sorted(blocked), combo=combo)


class Trial:
    """Bind a single source, configuration, code revision and hardware fingerprint."""

    def __init__(self, source, revision, options, features):
        """Choose before inference. Explicit benchmark modes never train the private guard."""
        self.path = pilot.home() / 'runtime-v2.json'
        self.host = pilot.host()
        self.name = key([source, revision, options, self.host, features])
        mode = os.getenv("AG_MEDIA_RUNTIME_MODE", "auto")
        self.mode = mode if mode in ("control", "trial") else "auto"
        self.row = history(self.path).get(self.name,{}) if self.mode=="auto" else {}
        self.group = "control" if self.mode=="control" else decide(self.row)
        self.allowed = set(features) - set(self.row.get("blocked",[])) if self.group=="candidate" else set()

    def finish(self, run, wall, result):
        """Ignore stale concurrent trials, cache hits, partial layers and unmeasured operations."""
        from voice_studio.model_manager import MANAGER
        plan = MANAGER.plan()
        decision = sorted(self.row.get("blocked",[]))
        learn = (self.mode=="auto" and not run.cached and not run.partial and
                 isinstance(result,dict) and math.isfinite(wall) and wall>0)
        if learn and (run.rejected or run.applied or self.group=="control"):
            try:
                with _LOCK:
                    data = history(self.path)
                    if data.get(self.name,{}) == self.row:
                        new = update(self.row,self.group,wall,run.applied,run.rejected)
                        data[self.name] = new
                        save(self.path,data)
                        decision = new["blocked"]
            except (OSError,ValueError) as exc:
                pilot.event("guard_unavailable",reason=type(exc).__name__)
        pilot.event("runtime_decision", host=self.host[:12], threads=plan.threads,
                    memory_mib=plan.memory_mib, budget_mib=plan.resident_mib,
                    mode=self.mode, group=self.group, cached=run.cached, partial=run.partial,
                    enabled=sorted(self.allowed), used=sorted(run.applied), blocked=decision,
                    rejected=sorted(run.rejected), wall_ms=wall)
