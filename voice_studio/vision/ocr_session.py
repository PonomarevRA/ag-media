"""Share at most two native Vision processes during one scene analysis."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
import json
import os
from queue import LifoQueue, Empty
import subprocess
from time import monotonic

from voice_studio import inference_pilot, service_pool

ACTIVE = ContextVar("scene_vision_sessions", default=None)


class Lane:
    """Own a single line-oriented child and serialize its request and response."""

    def __init__(self):
        """Start the child only when the first Vision crop reaches this lane."""
        self.process = None
        self.starts = self.calls = self.errors = 0

    def close(self):
        """Reap even a stalled helper and discard any partial response."""
        child, self.process = self.process, None
        if child is not None:
            if child.poll() is None:
                child.kill()
            child.wait()
            child.stdin.close()
            child.stdout.close()

    def exchange(self, child, paths):
        """Bound response size and require an ordered slot for every requested area."""
        child.stdin.write(json.dumps(paths).encode() + b"\n")
        child.stdin.flush()
        line = child.stdout.readline(16 * 1024 ** 2)
        if not line.endswith(b"\n"):
            raise ValueError("incomplete OCR response")
        rows = json.loads(line)
        if not isinstance(rows, list) or len(rows) != len(paths):
            raise ValueError("misaligned OCR response")
        return rows

    def read(self, pool, binary, paths, deadline):
        """Limit both writes and reads to the existing native batch budget."""
        self.calls += 1
        try:
            if self.process is None:
                self.process = subprocess.Popen([str(binary), "--stream"], stdin=subprocess.PIPE,
                                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                self.starts += 1
            reply = pool.submit(self.exchange, self.process, paths)
            rows = reply.result(timeout=max(0, deadline - monotonic()))
            # Vision returns null for an unreadable crop and [] for a valid blank image.
            if rows and all(row is None for row in rows):
                raise ValueError("Vision could not process any crop")
            return rows
        except (OSError, ValueError, subprocess.SubprocessError):
            self.errors += 1
            self.close()
            return None


class Sessions:
    """Lease workers across primary and UI crops without crossing scene boundaries."""

    def __init__(self, executor):
        """Use one warm child for sequential batches and a second only on overlap."""
        from voice_studio.hardware_schedule import current
        self.schedule = current("ocr") if "AG_MEDIA_OCR_BATCH" not in os.environ else None
        self.remote = None
        if service_pool.enabled("ocr") and (self.schedule is None or self.schedule.ocr):
            from voice_studio.vision.ocr_batch import Remote
            self.remote = Remote()
        self.executor = executor
        workers = 2
        if self.schedule and "VOICE_SCENE_OCR_WORKERS" not in os.environ:
            workers = self.schedule.workers
        self.lanes = [Lane() for _ in range(workers)]
        self.ready = LifoQueue()
        for lane in self.lanes:
            self.ready.put(lane)

    def read(self, binary, paths, deadline):
        """Return a lane on all paths so retries can start a fresh process."""
        try:
            lane = self.ready.get(timeout=max(0, deadline - monotonic()))
        except Empty:
            return None
        try:
            return lane.read(self.executor, binary, paths, deadline)
        finally:
            self.ready.put(lane)


@contextmanager
def scene_sessions():
    """Only bundled, hash-checked helpers use the streaming protocol."""
    if not inference_pilot.enabled() or os.getenv("AG_MEDIA_OCR_STREAM", "1") != "1":
        yield
        return
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="vision-io") as executor:
        sessions = Sessions(executor)
        token = ACTIVE.set(sessions)
        try:
            yield
        finally:
            ACTIVE.reset(token)
            if sessions.remote:
                sessions.remote.close()
            for lane in sessions.lanes:
                lane.close()
            inference_pilot.event("ocr_pool", calls=sum(x.calls for x in sessions.lanes),
                                  starts=sum(x.starts for x in sessions.lanes),
                                  failures=sum(x.errors for x in sessions.lanes))
