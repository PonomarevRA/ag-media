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
from voice_studio.core.analysis_cancel import AnalysisCancelled, CANCELLATION, POLL_SECONDS, check_cancelled

ACTIVE = ContextVar("scene_vision_sessions", default=None)
# The first request can compile Vision models on the Neural Engine. Leave
# room in the 25 s primary pass for a reply without slowing down warm calls.
STARTUP_SECONDS = 24
CHUNK_SECONDS = 8


def recover_vision_start():
    """Give a stalled Studio helper one retry. Leave library calls and opt-outs alone."""
    setting = os.getenv("AG_DAG_VISION")
    if setting is not None:
        return setting == "1"
    return inference_pilot.enabled() and os.getenv("AG_MEDIA_USE_CONTAINER") in ("0", "1")


def check_vision_cancelled():
    """Stop an opted-in request before starting another native or fallback operation."""
    if recover_vision_start():
        check_cancelled()


class Lane:
    """Own a single line-oriented child and serialize its request and response."""

    def __init__(self):
        """Start the child only when the first Vision crop reaches this lane."""
        self.process = None
        self.starts = self.calls = self.errors = 0
        self.startup_stalled = False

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

    def _reply(self, reply, stop):
        """Check cancellation while waiting for native I/O, sharing the lane deadline."""
        if recover_vision_start() and CANCELLATION.get() is not None:
            while not reply.done():
                check_cancelled()
                remaining = stop - monotonic()
                if remaining <= 0:
                    raise TimeoutError()
                try:
                    return reply.result(timeout=min(remaining, POLL_SECONDS))
                except TimeoutError:
                    continue
        return reply.result(timeout=max(0, stop - monotonic()))

    def read(self, pool, binary, paths, deadline, *, compiling=False):
        """Allow one cold initialization, always respecting the caller's earlier deadline."""
        started = monotonic()
        if started >= deadline:
            return None
        cold = self.process is None
        limit = STARTUP_SECONDS if cold else CHUNK_SECONDS
        if cold and compiling:
            # A cold ANE compile may outlast 24 s. Keep the original helper alive
            # within the existing startup + retry budget, reserving one warm batch.
            limit = max(limit, min(STARTUP_SECONDS + CHUNK_SECONDS, deadline - started - CHUNK_SECONDS))
        stop = min(deadline, started + limit)
        self.calls += 1
        try:
            if cold:
                check_vision_cancelled()
                self.process = subprocess.Popen([str(binary), "--stream"], stdin=subprocess.PIPE,
                                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                self.starts += 1
            check_vision_cancelled()
            # Prime each cold Vision process once. Its very first response may miss text.
            initial = None
            if cold and paths and os.getenv("AG_DAG_OCR_PRIME") == "1":
                initial = self._reply(pool.submit(self.exchange, self.process, paths[:1]), stop)[0]
                check_vision_cancelled()
            reply = pool.submit(self.exchange, self.process, paths)
            rows = self._reply(reply, stop)
            if initial is not None:
                inference_pilot.event("ocr_prime", same=initial == rows[0],
                                      first=len(initial), second=len(rows[0] or ()))
                # A priming response is diagnostic only. Keep normal null handling.
            # A completed future can bypass the polling loop entirely.
            check_vision_cancelled()
            # Vision returns null for an unreadable crop and [] for a valid blank image.
            if rows and all(row is None for row in rows):
                raise ValueError("Vision could not process any crop")
            self.startup_stalled = False
            if cold:
                inference_pilot.event("ocr_stream_ready", elapsed_ms=round((monotonic() - started) * 1000))
            return rows
        except AnalysisCancelled:
            self.close()
            raise
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            elapsed = monotonic() - started
            self.close()
            # Propagate a simultaneous stop before classifying this as a retryable failure.
            check_vision_cancelled()
            # Vision can also return only nulls after a slow, failed model load.
            # A short adaptive retry or a single unreadable image is not such a signal.
            failed_load = isinstance(error, TimeoutError) or (elapsed >= CHUNK_SECONDS and len(paths) > 1)
            if cold and failed_load and deadline >= started + STARTUP_SECONDS:
                self.startup_stalled = True
            inference_pilot.event("ocr_stream_error", cold=cold, reason=type(error).__name__,
                                  crops=len(paths), elapsed_ms=round(elapsed * 1000))
            self.errors += 1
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

    def startup_stalled(self):
        """Keep using a surviving stream even when its sibling failed to initialize."""
        if any(lane.process is not None for lane in self.lanes):
            return False
        if self.remote is not None and self.remote.startup_stalled:
            return True
        return any(lane.startup_stalled for lane in self.lanes)

    def read(self, binary, paths, deadline, *, compiling=False):
        """Return a lane on all paths so retries can start a fresh process."""
        try:
            lane = self.ready.get(timeout=max(0, deadline - monotonic()))
        except Empty:
            return None
        try:
            return lane.read(self.executor, binary, paths, deadline, compiling=compiling)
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
