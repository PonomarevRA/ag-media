"""Keep a private ag-container planner across uploads, with local scheduling on failure."""
import atexit
from contextlib import suppress
import json
import os
from pathlib import Path
from selectors import DefaultSelector, EVENT_READ, EVENT_WRITE
import subprocess
from threading import Lock
from time import monotonic

from voice_studio import inference_pilot as policy
from voice_studio.core.analysis_cancel import check_cancelled
from voice_studio.task_graph import schedule, validate, MAX_LINE

PROFILE = Path(__file__).resolve().with_name("docker-syscalls.json")


def command():
    """Use a local Docker engine only. No file mounts, user arguments or network access."""
    socket = os.getenv("AG_MEDIA_DOCKER_SOCKET", "/var/run/docker.sock")
    if not Path(socket).is_absolute() or not Path(socket).is_socket() or not PROFILE.is_file():
        raise OSError("local engine or profile unavailable")
    return ["docker", "--host", "unix://" + socket, "run", "--rm", "-i", "--pull=never",
            "--network=none", "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
            "--pids-limit=16", "--memory=160m", "--user", "10000:10000",
            "--security-opt", "seccomp=" + str(PROFILE), "ag-media-graph:pilot"]


def exchange(child, payload, deadline):
    """Poll nonblocking pipes so a frozen Docker client cannot hang Studio."""
    line = bytearray()
    with DefaultSelector() as selector:
        selector.register(child.stdin, EVENT_WRITE)
        while True:
            check_cancelled()
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError("planner deadline")
            if not selector.select(min(remaining, .1)):
                continue
            if payload:
                payload = payload[os.write(child.stdin.fileno(), payload[:4096]):]
                if not payload:
                    selector.unregister(child.stdin)
                    selector.register(child.stdout, EVENT_READ)
                continue
            chunk = os.read(child.stdout.fileno(), 4096)
            if not chunk or len(line) + len(chunk) > 4096:
                raise ValueError("invalid planner reply")
            line.extend(chunk)
            if b"\n" in chunk:
                return json.loads(line)


def verify(graph, starts):
    """Enforce dependencies and all peak resource limits independently of the backend."""
    capacity, nodes = graph
    if not isinstance(starts, list) or len(starts) != len(nodes):
        raise ValueError("invalid start count")
    if any(type(t) is not int or t < 0 for t in starts) or min(starts) != 0:
        raise ValueError("invalid start")
    events = []
    for index, (parents, costs, duration) in enumerate(nodes):
        start = starts[index]
        if any(starts[p] + nodes[p][2] > start for p in parents):
            raise ValueError("dependency violation")
        events.extend([(start, 1, costs), (start + duration, -1, costs)])
    used = [0, 0, 0]
    for _, sign, costs in sorted(events):
        for axis, cost in enumerate(costs):
            used[axis] += sign * cost
            if used[axis] > capacity[axis]:
                raise ValueError("capacity violation")


class Planner:
    """Serialize one numeric request per pipe. Busy callers compute locally without queuing."""

    def __init__(self):
        """Start the service lazily, with a cooldown after failures."""
        self.lock = Lock()
        self.child = None
        self.retry_at = 0

    def close(self):
        """EOF lets the planner exit normally and Docker remove its ephemeral container."""
        proc, self.child = self.child, None
        if proc is None:
            return
        try:
            with suppress(OSError):
                proc.stdin.close()
            try:
                proc.wait(timeout=1)
            except (OSError, subprocess.TimeoutExpired):
                with suppress(OSError, subprocess.TimeoutExpired):
                    proc.kill()
                    proc.wait(timeout=1)
        finally:
            with suppress(OSError):
                proc.stdout.close()

    def plan(self, graph):
        """Return a feasible plan and identify the actual execution backend."""
        validate(graph)
        if (os.getenv("AG_MEDIA_GRAPH_BACKEND") != "docker" or os.name != "posix"
                or monotonic() < self.retry_at or not self.lock.acquire(False)):
            return schedule(graph), "local"
        try:
            payload = json.dumps(graph, separators=(",", ":")).encode() + b"\n"
            if len(payload) > MAX_LINE:
                return schedule(graph), "local"
            if self.child and self.child.poll() is not None:
                self.close()
            cold = self.child is None
            if cold:
                self.child = subprocess.Popen(command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                              stderr=subprocess.DEVNULL, bufsize=0)
                os.set_blocking(self.child.stdin.fileno(), False)
            result = exchange(self.child, payload, monotonic() + (5 if cold else .75))
            verify(graph, result)
            policy.event("graph_service", cold=cold, pid=self.child.pid, tasks=len(result))
            return result, "ag-container"
        except BaseException as exc:
            self.close()
            if not isinstance(exc, (ValueError, OSError, subprocess.SubprocessError, RecursionError)):
                raise
            self.retry_at = monotonic() + 30
            policy.event("graph_fallback", reason=type(exc).__name__)
            return schedule(graph), "local"
        finally:
            self.lock.release()


PLANNER = Planner()
atexit.register(PLANNER.close)
