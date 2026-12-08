"""Propagate a Studio upload cancellation to its stage waits and child processes."""

from contextlib import contextmanager
from contextvars import ContextVar
import os
from select import select
import signal
from socket import MSG_PEEK, socket
import subprocess
from time import monotonic

CANCELLATION = ContextVar("studio_analysis_cancellation", default=None)
POLL_SECONDS = .15


class AnalysisCancelled(RuntimeError):
    """Unwind an explicitly stopped analysis without retrying or caching the stage."""


@contextmanager
def analysis_cancellation(event, *, connection=None):
    """Bind the event to this request and to tasks that copy its context."""
    token = CANCELLATION.set((event, connection) if event is not None else None)
    try:
        check_cancelled()
        yield
    finally:
        CANCELLATION.reset(token)


def disconnected(connection):
    """Discover a closed request socket without reading or discarding HTTP data."""
    if not isinstance(connection, socket):
        return False
    try:
        readable, _, _ = select([connection], [], [], 0)
        return bool(readable) and not connection.recv(1, MSG_PEEK)
    except BlockingIOError:
        return False
    except (OSError, ValueError):
        return True


def check_cancelled():
    """Stop a worker even when the browser disconnected before receiving its run ID."""
    scope = CANCELLATION.get()
    if scope is None:
        return
    event, connection = scope
    if event.is_set() or disconnected(connection):
        event.set()
        raise AnalysisCancelled("Анализ отменён.")


def acquire_for_analysis(lock, timeout=None):
    """Wait for one shared worker without delaying cancellation behind another job."""
    if CANCELLATION.get() is None:
        return lock.acquire() if timeout is None else lock.acquire(timeout=timeout)
    deadline = monotonic() + timeout if timeout is not None else None
    while True:
        check_cancelled()
        remaining = POLL_SECONDS if deadline is None else min(POLL_SECONDS, max(0, deadline - monotonic()))
        if lock.acquire(timeout=remaining):
            return True
        if deadline is not None and monotonic() >= deadline:
            return False


def kill_worker(process, *, isolated):
    """Stop only the subprocess created for this analysis and reap it."""
    if process.poll() is None:
        try:
            if isolated:
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
        except ProcessLookupError:
            pass
    process.wait()


def run_analysis_process(command, *, timeout, check=False, capture_output=False, **options):
    """Run a bounded child; only explicitly managed uploads use the cancellation loop."""
    if CANCELLATION.get() is None:
        return subprocess.run(command, timeout=timeout, check=check, capture_output=capture_output, **options)
    check_cancelled()
    if capture_output:
        options.update(stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    isolated = os.name == "posix"
    deadline = monotonic() + timeout
    with subprocess.Popen(command, start_new_session=isolated, **options) as process:
        try:
            while True:
                check_cancelled()
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(command, timeout)
                try:
                    stdout, stderr = process.communicate(timeout=min(POLL_SECONDS, remaining))
                    break
                except subprocess.TimeoutExpired:
                    continue
        except (AnalysisCancelled, subprocess.TimeoutExpired):
            kill_worker(process, isolated=isolated)
            raise
    check_cancelled()
    result = subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
    if check:
        result.check_returncode()
    return result


def analysis_check_output(command, *, timeout, **options):
    """Collect stdout from a cancellable local analysis child."""
    if CANCELLATION.get() is None:
        return subprocess.check_output(command, timeout=timeout, **options)
    return run_analysis_process(command, stdout=subprocess.PIPE, check=True, timeout=timeout, **options).stdout
