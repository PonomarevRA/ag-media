"""Hide optional MediaPipe import cost behind speech on a fresh Studio workspace."""

from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter

from voice_studio import inference_pilot
from voice_studio.core.optional_runtime import runtime_path, runtime_ready, runtime_environment
from voice_studio.core.worker_process import worker_command
from voice_studio.core.analysis_cancel import POLL_SECONDS, check_cancelled, kill_worker


_WARMING = Lock()
_CURRENT = ContextVar("activity_font_scan", default=None)


def join_font_scan():
    """Give an already running first-boot scan a bounded head start before worker fan-out."""
    child = _CURRENT.get()
    if child is None or child.poll() is not None:
        return
    start = perf_counter()
    while child.poll() is None and perf_counter() - start < 6:
        check_cancelled()
        try:
            child.wait(timeout=POLL_SECONDS)
        except subprocess.TimeoutExpired:
            continue
    inference_pilot.event("asd_font_wait", elapsed_ms=round((perf_counter() - start) * 1000),
                          ready=child.poll() == 0)


def needs_fonts():
    """Only prime managed MediaPipe packages that import Matplotlib for drawing."""
    if not inference_pilot.enabled() or os.getenv("AG_MEDIA_ASD_FONTS", "1") != "1":
        return False
    if os.getenv("VOICE_CLOTHING_PROFILE", "1") == "0" or not runtime_ready("mediapipe"):
        return False
    root = runtime_path("mediapipe")
    drawing = root / "mediapipe/tasks/python/vision/drawing_utils.py"
    if not (root / "matplotlib/font_manager.py").is_file() or not drawing.is_file():
        return False
    if "import matplotlib.pyplot" not in drawing.read_text(encoding="utf-8"):
        return False
    return not any(cache_folder().glob("fontlist-v*.json"))


def cache_folder():
    """Follow the current worker's configured Matplotlib cache location."""
    if os.getenv("MPLCONFIGDIR"):
        return Path(os.environ["MPLCONFIGDIR"]).expanduser()
    if sys.platform.startswith("linux"):
        return Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache") / "matplotlib"
    return Path.home() / ".matplotlib"


def publish_fonts(folder):
    """Link completed indexes only, preserving any cache concurrently created by a reader."""
    published = False
    for index in folder.glob("fontlist-v*.json"):
        if index.is_symlink() or not index.is_file() or not index.stat().st_size:
            continue
        try:
            content = json.loads(index.read_bytes())
        except (ValueError, OSError):
            continue
        if not isinstance(content, dict) or not isinstance(content.get("ttflist"), list):
            continue
        try:
            os.link(index, folder.parent / index.name)
        except FileExistsError:
            pass
        published = True
    return published


def start_scan(stack):
    """Keep disposable font locks and partial JSON files private even during cancellation."""
    cache = cache_folder()
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    scratch = stack.enter_context(TemporaryDirectory(dir=cache, prefix="ag-font-", ignore_cleanup_errors=True))
    env = runtime_environment("mediapipe", dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                                                MPLCONFIGDIR=scratch))
    command = worker_command(sys.executable, "voice_studio.vision.activity_startup")
    return subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, env=env)


@contextmanager
def prime_fonts():
    """Start one native font scan, pass no media and never hold up cancellation."""
    try:
        requested = needs_fonts()
    except (OSError, UnicodeError, RuntimeError):
        requested = False
    if not requested or not _WARMING.acquire(blocking=False):
        yield
        return
    with ExitStack() as stack:
        stack.callback(_WARMING.release)
        child = None
        started = perf_counter()
        try:
            child = start_scan(stack)
        except (OSError, ValueError, RuntimeError):
            inference_pilot.event("asd_fonts", status="unavailable")
        token = _CURRENT.set(child)
        try:
            yield
        finally:
            _CURRENT.reset(token)
            if child is not None:
                kill_worker(child, isolated=False)
                code = child.returncode
                inference_pilot.event("asd_fonts", status="ready" if code == 0 else "unfinished",
                                      scope_ms=round(1000 * (perf_counter() - started)))


if __name__ == "__main__":
    # Run only in the managed child. The parent owns the temporary directory.
    import matplotlib.font_manager

    folder = Path(os.environ["MPLCONFIGDIR"])
    if not folder.name.startswith("ag-font-") or not publish_fonts(folder):
        raise SystemExit(1)
