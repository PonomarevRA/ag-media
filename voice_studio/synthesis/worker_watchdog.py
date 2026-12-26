"""Detect stalled synchronization inside a disposable TTS process, never the Studio host."""

from contextlib import contextmanager
import os
import subprocess
import sys
from threading import Condition, Event, Thread, get_ident
from time import monotonic, process_time, thread_time

STALL_SECONDS = 300
STALLED_EXIT = 84


def _wait_site(thread_id):
    """Keep one active wait frame so a new short wait cannot reuse its address."""
    frame = sys._current_frames().get(thread_id)
    # Depending on the Python version join() delegates to a helper frame.
    while frame is not None:
        if frame.f_code in (Condition.wait.__code__, Thread.join.__code__):
            return frame, frame.f_lasti
        frame = frame.f_back
    return None


def _watch(thread_id, done, seconds, interval):
    """Ignore native inference, active worker threads and waits interrupted by real work."""
    previous = None
    since = monotonic()
    cpu_start = process_time() - thread_time()
    while not done.wait(interval):
        site = _wait_site(thread_id)
        # Subtract this observer's own CPU usage. Another thread may be doing the
        # real computation while the main thread is waiting for its result.
        cpu = process_time() - thread_time()
        now = monotonic()
        if site is None or previous != site or cpu - cpu_start >= .1:
            previous, since, cpu_start = site, now, cpu
        elif now - since >= seconds and not done.is_set() and _wait_site(thread_id) == site:
            # Worker owns one unpublished take. A normal shutdown would join the
            # very threads that are stuck, preventing the parent from recovering.
            os._exit(STALLED_EXIT)


@contextmanager
def monitor_worker(*, seconds=STALL_SECONDS, interval=5):
    """Arm only in a disposable synthesis worker's main entry point."""
    done = Event()
    watch = Thread(target=_watch, args=(get_ident(), done, seconds, interval), daemon=True)
    watch.start()
    try:
        yield
    finally:
        done.set()
        watch.join()


def _measured_run(command, *, env, timeout, input, **options):
    """Sample a supported one-shot worker and reap it even on timeout or interruption."""
    from voice_studio.core.synthesis_memory import watch_worker

    with subprocess.Popen(command, env=env, stdin=subprocess.PIPE, **options) as process:
        try:
            with watch_worker(env, process.pid):
                output, errors = process.communicate(input=input, timeout=timeout)
        except BaseException:
            process.kill()
            process.communicate()
            raise
        return subprocess.CompletedProcess(command, process.returncode, output, errors)


def run_worker(command, *, model_name, **options):
    """Distinguish a stalled wait from the overall render deadline and ordinary engine errors."""
    try:
        from voice_studio.core.synthesis_memory import adaptive_worker

        run = _measured_run if adaptive_worker(options.get("env")) else subprocess.run
        result = run(command, **options)
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"{model_name} превысила время синтеза. Повторите дубль.") from exc
    if result.returncode == STALLED_EXIT:
        raise ValueError(f"{model_name} зависла в ожидании внутренней операции. "
                         "Процесс остановлен. Повторите дубль.")
    return result
