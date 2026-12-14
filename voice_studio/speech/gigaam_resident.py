"""One lazy, isolated GigaAM process per Studio. The provider's SLOT serializes requests."""

import atexit
import json
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from threading import Lock, Thread, Timer, current_thread
from time import monotonic

from voice_studio.core.analysis_cancel import POLL_SECONDS, check_cancelled
from voice_studio.core.optional_runtime import runtime_environment
from voice_studio.core.worker_process import worker_command
from voice_studio.speech.embedding_protocol import file_signature


MAX_RESPONSE_BYTES = 32 * 1024 * 1024


def exchange(child, frame, output):
    """Keep blocking pipe reads and writes off the cancellable request thread."""
    try:
        child.stdin.write(frame)
        child.stdin.flush()
        output.put(child.stdout.readline(MAX_RESPONSE_BYTES + 1))
    except (OSError, ValueError):
        output.put(b"")


def receive(child, frame, sequence, deadline):
    """Bound the entire exchange including model startup and partial replies."""
    output = Queue(1)
    Thread(target=exchange, args=(child, frame, output), daemon=True).start()
    while True:
        check_cancelled()
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError("GigaAM worker timeout")
        try:
            line = output.get(timeout=min(POLL_SECONDS, remaining))
            break
        except Empty:
            continue
    check_cancelled()
    if len(line) > MAX_RESPONSE_BYTES or not line.endswith(b"\n"):
        raise ValueError("Missing or oversized GigaAM reply")
    reply = json.loads(line)
    if not isinstance(reply, dict) or reply.get("id") != sequence:
        raise ValueError("Mismatched GigaAM reply")
    body = reply.get("body")
    if (not isinstance(body, dict) or not isinstance(body.get("transcription"), list)
            or body.get("result") != {"language": "ru"}):
        raise ValueError("Invalid GigaAM reply")
    return body


class Resident:
    """Coordinate model lifetime with concurrent shutdown, idle expiry and statistics."""

    def __init__(self):
        """Start without an interpreter, timer or native model allocations."""
        self.lock = Lock()
        self.child = self.timer = self.key = None
        self.sequence = self.starts = self.requests = self.model_loads = 0

    def _stop(self):
        """Reap the owned process under the state lock, unblocking any pipe reader."""
        if self.timer:
            self.timer.cancel()
            self.timer = None
        if self.child is not None:
            child = self.child
            if child.poll() is None:
                child.kill()
            child.wait()
            child.stdin.close()
            child.stdout.close()
            self.child = self.key = None

    def close(self):
        """Drop weights on demand, even if a request is currently running."""
        with self.lock:
            self._stop()

    def _expire(self):
        """Ignore cancelled timer callbacks that were already waiting on the lock."""
        with self.lock:
            if current_thread() is self.timer:
                self._stop()

    def stats(self):
        """Count process starts and successful resident loads and requests."""
        with self.lock:
            pid = self.child.pid if self.child and self.child.poll() is None else None
            return dict(pid=pid, starts=self.starts, model_loads=self.model_loads, requests=self.requests)

    def _start(self, paths, threads):
        """Replace the process when a model artifact or effective thread count changes."""
        key = threads, [(str(path), file_signature(path)) for path in paths]
        if self.timer:
            self.timer.cancel()
            self.timer = None
        if self.child is not None and self.child.poll() is None and key == self.key:
            return False
        self._stop()
        command = worker_command(sys.executable, "voice_studio.speech.gigaam_worker",
                                 "--resident", threads, *paths)
        self.child = subprocess.Popen(command, env=runtime_environment("gigaam"),
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=subprocess.DEVNULL)
        self.key = key
        self.starts += 1
        return True

    def run(self, wav, paths, words, threads, idle, timeout):
        """Decode one fresh recording under SLOT. A failed exchange invalidates the process."""
        from voice_studio.inference_pilot import event

        deadline = monotonic() + timeout
        check_cancelled()
        try:
            with self.lock:
                fresh = self._start(paths, threads)
                child = self.child
                self.sequence += 1
                sequence = self.sequence
            request = dict(id=sequence, wav=str(Path(wav).absolute()), words=words)
            frame = json.dumps(request).encode() + b"\n"
            if len(frame) > 65536:
                raise ValueError("GigaAM request too large")
            body = receive(child, frame, sequence, deadline)
            with self.lock:
                if child is not self.child:
                    raise ValueError("GigaAM worker closed")
                self.model_loads += int(fresh)
                self.requests += 1
                self.timer = Timer(idle, self._expire)
                self.timer.daemon = True
                self.timer.start()
            event("gigaam_request", pid=child.pid, threads=threads, model_loaded=fresh)
            return body
        except BaseException:
            self.close()
            raise


RESIDENT = Resident()
atexit.register(RESIDENT.close)
