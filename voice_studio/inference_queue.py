"""Opt-in, process-local model queues. Public diagnostics never carry model inputs."""
from contextlib import contextmanager
from math import isfinite
import json
import os
from pathlib import Path
import re
import stat
from tempfile import NamedTemporaryFile

from voice_studio import inference_pilot, service_pool

_SWITCH = "AG_MEDIA_OBSERVED_QUEUE"
_FLAGS = {"ocr": "AG_MEDIA_OCR_BATCH", "whisper": "AG_MEDIA_WHISPER_BATCH",
          "tts": "AG_MEDIA_RESIDENT_TTS"}
_COUNTERS = ("queued", "running", "accepted", "completed", "failed", "expired",
             "cancelled", "rejected", "queueMs", "computeMs", "publishErrors")
_tts = None


def enabled():
    """Allow only the prepared pilot, never a switch supplied in an upload."""
    return os.name == "posix" and inference_pilot.enabled() and os.getenv(_SWITCH) == "1"


def configure():
    """Enable eligible residents together, preserving explicit opt-outs and legacy builds."""
    global _tts
    if not enabled():
        return
    try:
        from voice_studio.graph_resident import sdk_root
        root = sdk_root()
        if root is None or not (root / "ag_container/observed.py").is_file():
            raise ImportError("Observed SDK unavailable")
        from ag_container import observed
        if Path(observed.__file__).resolve() != root / "ag_container/observed.py":
            raise ImportError("Unexpected SDK")
        service_pool._root(os.environ)
    except (ImportError, ValueError, OSError):
        os.environ[_SWITCH] = "0"
        inference_pilot.event("observed_queue_unavailable")
        return
    for flag in _FLAGS.values():
        os.environ.setdefault(flag, "1")
    if _tts is None and os.getenv(_FLAGS["tts"]) == "1":
        _tts = observed.ObservedQueue(8)


@contextmanager
def synthesis_slot(deadline, check):
    """Keep TTS jobs on the original calling thread with their cancellation context."""
    if not enabled() or _tts is None:
        yield
        return
    from ag_container.observed import BusyError
    try:
        with _tts.slot(deadline, check):
            yield
    except BusyError as error:
        raise ValueError("Очередь синтеза заполнена. Повторите запрос позже.") from error


def _publish(directory, stats):
    """Atomically replace a small private snapshot without touching the inference socket."""
    target = directory / "queue.json"
    temporary = None
    try:
        with NamedTemporaryFile(dir=directory, delete=False) as output:
            temporary = Path(output.name)
            output.write(json.dumps(stats, allow_nan=False).encode())
        temporary.replace(target)
    finally:
        if temporary:
            temporary.unlink(missing_ok=True)


def serve(directory, handler, *, serial, **limits):
    """Attach the monitor at the AGC1 batch boundary, preserving the legacy SDK path."""
    if enabled():
        from ag_container.observed import serve_observed
        return serve_observed(directory, handler, serial=serial,
                              publish=lambda stats: _publish(directory, stats), **limits)
    from ag_container.resident_batch import serve_batched
    return serve_batched(directory, handler, new_session=dict, stream_replies=serial, **limits)


@contextmanager
def _regular(path):
    """Do not block the status endpoint on symlinks, devices or named pipes."""
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW), "rb") as handle:
        info = os.fstat(handle.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.getuid()
                or info.st_mode & 0o077):
            raise ValueError("Invalid queue state")
        yield handle


def _live(directory):
    """Ignore stale counters when the server released its lifetime lock or crashed."""
    import fcntl
    service_pool._private(directory)
    with _regular(directory / "server.lock") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            return None
        except BlockingIOError:
            pass
        with _regular(directory / "queue.json") as source:
            raw = source.read(4097)
        if len(raw) > 4096:
            return None
        data = json.loads(raw)
    if not isinstance(data, dict) or not isinstance(data.get("workerId"), str):
        return None
    if not re.fullmatch("[0-9a-f]{32}", data["workerId"]):
        return None
    for name in _COUNTERS:
        value = data.get(name)
        if type(value) not in (int, float) or not 0 <= value <= 1e18 or not isfinite(value):
            return None
    for name, count in (("waitingIds", "queued"), ("runningIds", "running")):
        ids = data.get(name)
        if not isinstance(ids, list) or len(ids) != data[count] or len(ids) > 4:
            return None
        if any(type(value) is not int or not 1 <= value <= 2**63 for value in ids):
            return None
    return data


def _add(lane, data):
    """Combine concurrent execution profiles without disclosing their names or paths."""
    for name in _COUNTERS:
        lane[name] += data[name]
    lane["epochs"].append(data["workerId"])
    for key, state in (("waitingIds", "queued"), ("runningIds", "running")):
        for number in data[key]:
            lane["active"].append(dict(workerId=data["workerId"], requestId=number, state=state))


def snapshot():
    """Return live counts and cumulative milliseconds per worker epoch, never historical results."""
    lanes = {name: dict.fromkeys(_COUNTERS, 0) for name in _FLAGS}
    active = enabled()
    for name, lane in lanes.items():
        lane.update(epochs=[], active=[], enabled=active and os.getenv(_FLAGS[name]) == "1")
    if active:
        if _tts is not None:
            _add(lanes["tts"], _tts.snapshot())
        root = os.getenv("AG_MEDIA_SERVICE_ROOT")
        if root:
            try:
                folders = list(service_pool._private(Path(root)).iterdir())
            except (OSError, ValueError):
                folders = []
            for directory in folders:
                match = re.fullmatch(r"(whisper|ocr)-[0-9a-f]{32}", directory.name)
                if match:
                    try:
                        stats = _live(directory)
                    except (OSError, ValueError, RecursionError):
                        continue
                    if stats:
                        _add(lanes[match[1]], stats)
    return dict(enabled=active, lanes=lanes)
