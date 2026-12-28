"""Keep a private ag-container planner across uploads, with local scheduling on failure."""
import atexit
from contextlib import suppress
import json
import os
from pathlib import Path
from selectors import DefaultSelector, EVENT_READ, EVENT_WRITE
import subprocess
import sys
from threading import Lock, Thread
from time import monotonic

from voice_studio import ag_container, inference_pilot as policy
from voice_studio.core import container_sdk, memory_budget
from voice_studio.core.analysis_cancel import check_cancelled
from voice_studio.graph_resident import PLANNER_MIB, ResidentPlanner, sdk_root
from voice_studio.task_graph import schedule, validate, MAX_LINE

PROFILE = Path(__file__).resolve().with_name("docker-syscalls.json")
DOCKER_MIB = 160


def select_backend():
    """Auto never probes Docker. A configured Linux root takes priority over the SDK."""
    if not container_sdk.allowed():
        return "local"
    requested = os.getenv("AG_MEDIA_GRAPH_BACKEND", "auto")
    if requested == "open":
        return "open"
    if requested != "auto":
        if os.name != "posix":
            return "local"
        return requested if requested in ("native", "resident", "docker") else "local"
    if os.getenv("AG_MEDIA_PILOT") == "0":
        return "local"
    if sys.platform == "linux" and os.getenv("AG_MEDIA_CONTAINER_HOME"):
        return "native"
    if os.name == "posix" and sdk_root():
        return "resident"
    # Only Studio opts in automatically. Standalone library callers stay in-process.
    return "open" if os.getenv("AG_MEDIA_USE_CONTAINER") == "1" else "local"


def native_command():
    """Run the prepared Linux container without a shell, an engine or a host interpreter."""
    home = Path(os.getenv("AG_MEDIA_CONTAINER_HOME", ""))
    if sys.platform != "linux" or not home.is_absolute():
        raise OSError("Expected an absolute Linux container home")
    binary = home / "ag-container"
    root = home / "planner"
    python = root / "usr/local/bin/python3"
    script = root / "task_graph.py"
    for path in (home, root, binary, root / "usr", root / "usr/local", python.parent, python, script):
        if path.is_symlink() or path.stat().st_mode & 0o022:
            raise PermissionError("Unsafe container installation")
    for path in (binary, python):
        if not path.is_file() or not os.access(path, os.X_OK):
            raise OSError("Missing container executable")
    expected = Path(__file__).with_name("task_graph.py").read_bytes()
    if not script.is_file() or script.stat().st_size != len(expected) or script.read_bytes() != expected:
        raise OSError("Container planner version mismatch")
    return [str(binary), "--netns", "--timeout-ms", "900000", "--memory-mib", str(PLANNER_MIB),
            str(root), "/usr/local/bin/python3", "-I", "-B", "-S", "-u", "/task_graph.py"]


def command():
    """Use a local Docker engine only. No file mounts, user arguments or network access."""
    socket = os.getenv("AG_MEDIA_DOCKER_SOCKET", "/var/run/docker.sock")
    if not Path(socket).is_absolute() or not Path(socket).is_socket() or not PROFILE.is_file():
        raise OSError("local engine or profile unavailable")
    return ["docker", "--host", "unix://" + socket, "run", "--rm", "-i", "--pull=never",
            "--network=none", "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
            "--pids-limit=16", f"--memory={DOCKER_MIB}m", "--user", "10000:10000",
            "--security-opt", "seccomp=" + str(PROFILE), "ag-media-graph:pilot"]


def exchange(child, payload, deadline):
    """Poll nonblocking pipes so a frozen container cannot hang Studio."""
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
    used = [0] * len(capacity)
    for _, sign, costs in sorted(events):
        for axis, cost in enumerate(costs):
            used[axis] += sign * cost
            if used[axis] > capacity[axis]:
                raise ValueError("capacity violation")


def _release_on_exit(proc, lease):
    """Reap idle exits too. This watcher owns only its original child's grant."""
    proc.wait()
    lease.release()


class Planner:
    """Serialize numeric requests. Busy callers compute locally without queuing."""

    def __init__(self):
        """Start the service lazily, with a cooldown after failures."""
        self.lock = Lock()
        self.child = None
        self.watcher = None
        self.retry_at = 0
        self.verified = {}
        self.backend = None
        self.resident = None

    def close(self):
        """Keep shutdown from detaching a child partway through a launch or restart."""
        with self.lock:
            self._close_locked()
            self.retry_at = 0

    def _close_locked(self):
        """Release the private endpoint or send EOF to the external planner."""
        self.verified.clear()
        if self.resident is not None:
            with suppress(OSError):
                self.resident.close()
            self.resident = None
        proc, self.child = self.child, None
        watcher, self.watcher = self.watcher, None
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
            # A timed-out child keeps its original watcher until it really exits.
            if watcher is not None and proc.returncode is not None:
                watcher.join(timeout=1)

    def _start(self, backend):
        """Charge the configured container limit once per pipe-based child."""
        lease = memory_budget.reserve(DOCKER_MIB if backend == "docker" else PLANNER_MIB)
        try:
            if backend == "open":
                self.child = ag_container.spawn()
            else:
                args = native_command() if backend == "native" else command()
                self.child = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                              stderr=subprocess.DEVNULL, bufsize=0)
        except BaseException:
            lease.release()
            raise
        try:
            watcher = Thread(target=_release_on_exit, args=(self.child, lease), daemon=True)
            watcher.start()
        except RuntimeError as error:
            # Do not leave an unsupervised child running after thread exhaustion.
            with suppress(OSError):
                self.child.kill()
            _release_on_exit(self.child, lease)
            raise OSError("Cannot monitor planner exit") from error
        self.watcher = watcher
        if os.name == "posix":
            os.set_blocking(self.child.stdin.fileno(), False)

    def _request(self, backend, payload):
        """Send only validated numeric requests to the selected service."""
        if backend == "resident":
            if self.resident is None:
                self.resident = ResidentPlanner()
            return self.resident.request(payload)
        cold = self.child is None
        if cold:
            self._start(backend)
        transfer = exchange if os.name == "posix" else ag_container.windows_exchange
        result = transfer(self.child, payload, monotonic() + (5 if cold else .75))
        return result, self.child.pid, cold

    def plan(self, graph):
        """Verify the chosen service's answer and report the actual execution backend."""
        validate(graph)
        check_cancelled()
        if not self.lock.acquire(False):
            return schedule(graph), "local"
        backend = "local"
        try:
            backend = select_backend()
            if len(graph[0]) == 4 and backend in ("native", "docker"):
                # Older external worker images only speak the three-resource protocol.
                return schedule(graph), "local"
            if backend != self.backend:
                self._close_locked()
                self.backend = backend
                self.retry_at = 0
            if backend == "local" or monotonic() < self.retry_at:
                return schedule(graph), "local"
            payload = json.dumps(graph, separators=(",", ":")).encode() + b"\n"
            if len(payload) > MAX_LINE:
                return schedule(graph), "local"
            # Only exact numeric plans are reusable. Never cache media, live tasks or failures.
            reusable = backend in ("open", "resident")
            if self.child is not None and self.child.poll() is not None:
                self._close_locked()
            if reusable and payload in self.verified:
                policy.event("graph_cache", backend=backend, tasks=len(graph[1]))
                return list(self.verified[payload]), f"ag-container-{backend}-cache"
            result, pid, cold = self._request(backend, payload)
            check_cancelled()
            verify(graph, result)
            if reusable:
                if len(self.verified) >= 16:
                    del self.verified[next(iter(self.verified))]
                self.verified[payload] = tuple(result)
            policy.event("graph_service", backend=backend, cold=cold, pid=pid, tasks=len(result))
            return result, "ag-container-" + backend
        except BaseException as exc:
            self._close_locked()
            if not isinstance(exc, (ImportError, ValueError, OSError, subprocess.SubprocessError, RecursionError)):
                raise
            check_cancelled()
            self.retry_at = monotonic() + 30
            policy.event("graph_fallback", backend=backend, reason=type(exc).__name__)
            return schedule(graph), "local"
        finally:
            self.lock.release()


PLANNER = Planner()
atexit.register(PLANNER.close)
