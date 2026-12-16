"""Keep the trusted geometry interpreter warm between uploads on POSIX hosts."""

import atexit
import hashlib
import json
import os
from pathlib import Path
from selectors import DefaultSelector, EVENT_READ, EVENT_WRITE
import signal
import subprocess
import sys
from threading import Lock
from time import monotonic

from voice_studio import inference_pilot
from voice_studio.core.analysis_cancel import check_cancelled, POLL_SECONDS
from voice_studio.core.worker_process import worker_command
from voice_studio.model_manager import MANAGER

MODULE = "voice_studio.vision.geometry_resident"
MAX_REQUEST = 65536
MAX_REPLY = 32 * 1024 * 1024


def exchange(child, request, deadline):
    """Check cancellation while starting, writing and reading even a partial reply."""
    pending = memoryview(request)
    response = bytearray()
    with DefaultSelector() as selector:
        selector.register(child.stdin, EVENT_WRITE)
        while True:
            check_cancelled()
            left = deadline - monotonic()
            if left <= 0:
                raise TimeoutError("Geometry deadline reached")
            if not selector.select(min(left, POLL_SECONDS)):
                continue
            if pending:
                sent = os.write(child.stdin.fileno(), pending[:4096])
                pending = pending[sent:]
                if not pending:
                    selector.unregister(child.stdin)
                    selector.register(child.stdout, EVENT_READ)
                continue
            chunk = os.read(child.stdout.fileno(), 65536)
            if not chunk or len(response) + len(chunk) > MAX_REPLY:
                raise ValueError("Incomplete or oversized geometry reply")
            response.extend(chunk)
            if chunk.endswith(b"\n"):
                return json.loads(response)


class GeometryWorker:
    """Own a single interpreter and the decoder processes in its private group."""

    def __init__(self):
        """Defer child creation to the first admitted request."""
        self.lock = Lock()
        self.child = self.key = None
        self.sequence = 0

    def close(self):
        """End the private process group, including a blocked FFmpeg, before cleanup."""
        child = self.child
        self.child = self.key = None
        if child is None:
            return
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except PermissionError:
            # Some sandboxed hosts deny signaling a group after its last member exited.
            if child.poll() is None:
                raise
        child.wait()
        child.stdin.close()
        child.stdout.close()

    def request(self, python, folder, env, deadline):
        """Reload on any effective runtime or module snapshot change. Never reuse results."""
        key = hashlib.sha256(json.dumps([str(python), env], sort_keys=True).encode()).digest()
        cold = self.child is None or self.key != key
        if cold:
            self.close()
            self.child = subprocess.Popen(
                worker_command(python, MODULE, unbuffered=True), env=env, start_new_session=True,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
            self.key = key
            os.set_blocking(self.child.stdin.fileno(), False)
        self.sequence += 1
        request = json.dumps([self.sequence, str(Path(folder).absolute())]).encode() + b"\n"
        if len(request) > MAX_REQUEST:
            raise ValueError("Oversized geometry request")
        response = exchange(self.child, request, deadline)
        check_cancelled()
        if not isinstance(response, dict) or response.get("id") != self.sequence:
            raise ValueError("Unexpected geometry response")
        rows = response.get("rows")
        if not isinstance(rows, list) or not all(isinstance(row, dict) and type(row.get("timeMs")) is int
                                                for row in rows):
            raise ValueError("Invalid geometry rows")
        inference_pilot.event("geometry_resident", cold=cold, pid=self.child.pid, samples=len(rows))
        return rows


WORKER = GeometryWorker()


def try_geometry(python, folder, env, deadline):
    """Decline busy or unqualified work. A broken exchange releases its entire group."""
    if (os.name != "posix" or not inference_pilot.enabled()
            or os.getenv("AG_MEDIA_GEOMETRY_RESIDENT", "1") != "1"):
        return None
    check_cancelled()
    if not WORKER.lock.acquire(blocking=False):
        return None
    try:
        with MANAGER.lease("geometry", 384, WORKER.close) as allowed:
            if not allowed:
                return None
            try:
                return WORKER.request(python, folder, env, deadline)
            except BaseException as exc:
                WORKER.close()
                if not isinstance(exc, (OSError, ValueError, subprocess.SubprocessError)):
                    raise
                check_cancelled()
                inference_pilot.event("geometry_resident_fallback", reason=type(exc).__name__)
                return None
    finally:
        WORKER.lock.release()


def serve():
    """Read only the private pipe. Release each request's frame observations after delivery."""
    from voice_studio.vision.geometry_track import run

    while line := sys.stdin.buffer.readline(MAX_REQUEST + 1):
        if len(line) > MAX_REQUEST or not line.endswith(b"\n"):
            return
        sequence, folder = json.loads(line)
        payload = json.dumps({"id": sequence, "rows": run(Path(folder))}, allow_nan=False)
        print(payload, flush=True)
        del payload, folder, line


if __name__ == "__main__":
    serve()
else:
    atexit.register(WORKER.close)
