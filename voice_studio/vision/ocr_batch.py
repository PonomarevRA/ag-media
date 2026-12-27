"""Group private Vision crop requests across uploads, preserving each caller's order."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
from math import isfinite
import os
from pathlib import Path
import re
import stat
import sys
from threading import Lock
from time import monotonic
from uuid import uuid4

from voice_studio import inference_pilot as pilot, service_pool
from voice_studio.core.worker_process import worker_command
from voice_studio.vision.ocr_session import STARTUP_SECONDS

LIMIT = 12
TOKEN = re.compile(r"[0-9a-f]{32}")


def _remaining(deadline):
    """Carry one caller budget through lock acquisition, startup and native inference."""
    left = deadline - monotonic()
    if left <= 0:
        raise TimeoutError("OCR batch expired")
    return left


class Remote:
    """Reuse one channel per scene and isolate worker budgets in separate queues."""

    def __init__(self):
        """Defer startup until a verified bundled helper receives its first crop."""
        self.lock = Lock()
        self.client = self.folder = None
        self.disabled = False
        self.startup_stalled = False

    def close(self):
        """Release this connection while retaining native workers for the next scene."""
        if self.client is not None:
            self.client.close()
            self.client = None

    def connect(self, binary, workers, deadline):
        """Address the exact native helper revision and allowed concurrency."""
        from ag_container.resident import connect_or_start
        profile = f"vision1/{workers}/{pilot.digest(binary)}"
        folder = service_pool.directory("ocr", profile)
        if self.client is None or folder != self.folder:
            self.close()
            command = worker_command(sys.executable, "voice_studio.vision.ocr_batch", folder, workers)
            self.client = connect_or_start(folder, command, timeout=_remaining(deadline))
            self.folder = folder

    def _request(self, paths, deadline):
        """Grant temporary access to only the submitted crops without copying pixels."""
        tokens = []
        with ExitStack() as cleanup:
            for source in paths:
                if not stat.S_ISREG(os.lstat(source).st_mode):
                    raise ValueError("Expected a regular crop")
                token = uuid4().hex
                target = self.folder / token
                os.link(source, target, follow_symlinks=False)
                cleanup.callback(target.unlink, missing_ok=True)
                tokens.append(token)
            payload = json.dumps([deadline, tokens]).encode()
            answer = json.loads(self.client.request(payload, timeout=_remaining(deadline)))
        rows = answer.pop("rows")
        if not isinstance(rows, list) or len(rows) != len(paths):
            raise ValueError("Misaligned Vision batch")
        self.startup_stalled = answer.get("startup_stalled") is True
        pilot.event("ocr_batch", crops=len(paths), **answer)
        return rows

    def prefix(self, binary, paths, workers, deadline):
        """Keep completed groups and allow ordinary Vision to retry the unfinished suffix."""
        if self.disabled or not self.lock.acquire(timeout=max(0, deadline - monotonic())):
            return []
        rows = []
        try:
            self.connect(binary, workers, deadline)
            width = LIMIT * workers
            for start in range(0, len(paths), width):
                chunk = paths[start:start + width]
                # Only the service knows whether the selected lanes are already warm.
                rows.extend(self._request(chunk, min(deadline, monotonic() + STARTUP_SECONDS + 1)))
                if self.startup_stalled:
                    break
        except (OSError, ValueError, ImportError, TypeError, KeyError, AttributeError, RuntimeError) as exc:
            self.close()
            self.disabled = True
            pilot.event("ocr_batch_fallback", reason=type(exc).__name__, completed=len(rows))
        finally:
            self.lock.release()
        return rows


def cost(session, packet):
    """Reject untrusted paths before any native worker receives input."""
    try:
        deadline, tokens = json.loads(packet)
    except (ValueError, RecursionError, TypeError) as exc:
        raise ValueError("Invalid Vision message") from exc
    if (type(deadline) is not float or not isfinite(deadline) or
            not isinstance(tokens, list) or not 1 <= len(tokens) <= 2 * LIMIT):
        raise ValueError("Invalid Vision request")
    if not all(isinstance(t, str) and TOKEN.fullmatch(t) for t in tokens):
        raise ValueError("Invalid crop token")
    session.update(deadline=deadline, tokens=tokens)
    return len(tokens)


class Dispatcher:
    """Collect compatible requests into one or two bounded native stream calls."""

    def __init__(self, folder, binary, lanes, pool, io):
        """All Vision children belong to the service and survive client disconnects."""
        self.folder, self.binary, self.lanes = folder, binary, lanes
        self.pool, self.io = pool, io
        self.sequence = 0

    def _paths(self, tokens):
        """Resolve only regular files scoped to this private service directory."""
        paths = []
        for token in tokens:
            path = self.folder / token
            if not stat.S_ISREG(path.lstat().st_mode):
                raise ValueError("Invalid crop")
            paths.append(str(path))
        return paths

    def _read(self, paths, deadline):
        """Use at most 12 crops per helper. A failed lane only invalidates its own slots."""
        chunks = [paths]
        if len(self.lanes) == 2 and len(paths) >= LIMIT:
            middle = len(paths) // 2
            chunks = [paths[:middle], paths[middle:]]
        pending = []
        for lane, chunk in zip(self.lanes, chunks):
            future = self.pool.submit(lane.read, self.io, self.binary, chunk, deadline)
            pending.append((future, len(chunk)))
        rows = []
        for future, size in pending:
            rows.extend(future.result() or [None] * size)
        return rows, len(chunks)

    def __call__(self, requests):
        """Never return another session's rows, including after missing or stale files."""
        replies = [None] * len(requests)
        paths, ranges = [], []
        # Keep the earliest client deadline. Lane starts its own native timer
        # after queue admission so dispatch time cannot hide a startup timeout.
        deadline = float("inf")
        for i, (session, _) in enumerate(requests):
            tokens = session.pop("tokens")
            try:
                _remaining(session["deadline"])
                crops = self._paths(tokens)
            except (OSError, ValueError):
                continue
            deadline = min(deadline, session["deadline"])
            start = len(paths)
            paths.extend(crops)
            ranges.append((i, start, len(paths)))
        if not paths:
            return replies
        self.sequence += 1
        rows, calls = self._read(paths, deadline)
        starts = sum(lane.starts for lane in self.lanes)
        stalled = all(lane.startup_stalled for lane in self.lanes[:calls])
        for index, start, stop in ranges:
            payload = dict(rows=rows[start:stop], pid=os.getpid(), group=self.sequence,
                           clients=len(ranges), group_crops=len(paths), native_calls=calls,
                           lifetime_starts=starts, startup_stalled=stalled)
            replies[index] = json.dumps(payload, allow_nan=False).encode()
        return replies


def serve(folder, workers):
    """Use the local, verified Swift helper. The socket accepts no executable paths."""
    from voice_studio.inference_queue import serve as run_queue
    from voice_studio.vision.ocr_session import Lane
    binary = pilot.bundled_helper(Path(__file__).with_name("native") / "scene_ocr.swift", "scene-ocr")
    if not binary or workers not in (1, 2):
        raise ValueError("Unsupported Vision helper")
    lanes = [Lane() for _ in range(workers)]
    with ThreadPoolExecutor(workers) as io, ThreadPoolExecutor(workers) as pool:
        dispatcher = Dispatcher(folder, binary, lanes, pool, io)
        try:
            run_queue(folder, dispatcher, serial=False, cost=cost, capacity=workers * LIMIT,
                      max_clients=4, max_bytes=2048, window_seconds=.002, idle_seconds=pilot.idle_seconds())
        finally:
            for lane in lanes:
                lane.close()


if __name__ == "__main__":
    serve(Path(sys.argv[1]), int(sys.argv[2]))
