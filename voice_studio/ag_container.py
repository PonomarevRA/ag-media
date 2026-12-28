"""Open AG Container transport for Studio's trusted numeric scheduling graphs.

The Studio interpreter starts one fixed worker. No external SDK, socket, model
paths, user commands or Docker daemon are part of this transport. This process
boundary is not a sandbox for third-party code.
"""
from concurrent.futures import Future
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Thread
from time import monotonic

from voice_studio.core.analysis_cancel import check_cancelled


def spawn():
    """Launch only the bundled planner with anonymous pipes and no user site packages."""
    worker = Path(__file__).resolve().with_name("task_graph.py")
    env = {key: os.environ[key] for key in ("SYSTEMROOT", "WINDIR") if key in os.environ}
    return subprocess.Popen(
        [sys.executable, "-I", "-B", "-S", "-u", str(worker)],
        cwd=worker.parent, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL, bufsize=0, close_fds=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def _transfer(child, payload, reply):
    """Transfer one bounded line on platforms where selectors cannot poll pipes."""
    try:
        pending = memoryview(payload)
        while pending:
            count = child.stdin.write(pending)
            if not count:
                raise BrokenPipeError("planner stopped reading")
            pending = pending[count:]
        line = child.stdout.readline(4097)
        if len(line) > 4096 or not line.endswith(b"\n"):
            raise ValueError("invalid planner reply")
        reply.set_result(json.loads(line))
    except (OSError, ValueError, RecursionError) as error:
        reply.set_exception(error)


def windows_exchange(child, payload, deadline):
    """Keep cancellation responsive even if the Windows worker blocks in a pipe."""
    reply = Future()
    io = Thread(target=_transfer, args=(child, payload, reply), daemon=True)
    try:
        io.start()
    except RuntimeError as error:
        raise OSError("Cannot start planner transport") from error
    try:
        while not reply.done():
            check_cancelled()
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError("planner deadline")
            io.join(min(remaining, .05))
        return reply.result()
    finally:
        if io.is_alive():
            if not reply.done():
                child.kill()
            io.join(timeout=1)
