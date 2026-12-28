"""Keep verified video frames and the scene clock private to a short upload."""

from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import os
from pathlib import Path

from voice_paths import temporary_directory
from voice_studio.inference_pilot import enabled
from voice_studio.vision.scene.selection import scene_source_inputs

MAX_CONTINUOUS_MS = 120_000


@dataclass
class UploadFrames:
    """Scene jobs inherit this object. Geometry reads it only after those jobs finish."""

    source: Path
    original: tuple
    scope: ExitStack
    shared: Path | None = None
    signature: tuple | None = None
    shared_size: tuple | None = None
    video_end_ms: int | None = None
    stamps: tuple | None = None
    inputs: tuple | None = None
    clock: tuple | None = None


_UPLOAD = ContextVar("geometry_upload_frames", default=None)


def identity(path):
    """Treat unavailable or replaced input as a cache miss."""
    try:
        info = path.stat()
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns
    except OSError:
        return None


@contextmanager
def geometry_scope(source, active):
    """Release scratch space after geometry even on cancellation or upload failure."""
    with ExitStack() as stack:
        state = None
        if active and enabled() and os.getenv("AG_MEDIA_REUSE_GEOMETRY", "1") == "1":
            signature = identity(source)
            if signature is not None:
                state = UploadFrames(source.resolve(), signature, stack)
        token = _UPLOAD.set(state)
        try:
            yield
        finally:
            _UPLOAD.reset(token)


def frame_directory(source, work):
    """Lend scratch space to just the shared video, keeping speech files short-lived."""
    state = _UPLOAD.get()
    if state is None or Path(source).resolve() != state.source:
        return work
    try:
        directory = state.scope.enter_context(temporary_directory(prefix="geometry-"))
    except OSError:
        return work
    return Path(directory)


def remember_shared(source, target, points, *, size=None, video_end_ms=None):
    """Use only a validated CFR store whose millisecond clock is unambiguous."""
    state = _UPLOAD.get()
    if state is None or Path(source).resolve() != state.source:
        return
    stamps = []
    for seconds in points:
        millis = seconds * 1000
        # FFmpeg's six-digit pts_time may round by 0.05 ms below 120 seconds.
        # Leave room for packet precision and reject ties at the half-ms boundary.
        if abs(millis - round(millis)) > .44:
            return
        stamps.append(round(millis))
    state.shared = target.resolve()
    state.signature = identity(target)
    state.shared_size = size
    state.video_end_ms = video_end_ms
    state.stamps = tuple(stamps)


def verified_video_end(source):
    """Reuse a validated video clock only inside its upload while both files are unchanged."""
    state = _UPLOAD.get()
    if state is None or state.video_end_ms is None or state.signature is None:
        return None
    if Path(source).resolve() != state.shared or identity(state.shared) != state.signature:
        return None
    if identity(state.source) != state.original:
        return None
    return state.video_end_ms


def remember_clock(inputs, frames, native_cuts):
    """Copy the native clock before the scene stage merges editor boundaries."""
    state = _UPLOAD.get()
    if state is None:
        return
    state.inputs = state.clock = None
    if not frames or len(frames) > 18000:
        return
    if state.stamps is not None:
        if len(state.stamps) != len(frames):
            return
        for index, frame in enumerate(frames):
            if frame != (index, state.stamps[index]):
                return
    state.inputs = tuple(inputs)
    state.clock = tuple(frames), tuple(native_cuts)


def geometry_input(source, formats):
    """Return only exact whole-clip matches. Ignore stale paths and different seeks."""
    state = _UPLOAD.get()
    if state is None or Path(source).resolve() != state.source or identity(state.source) != state.original:
        return source, None
    path = state.source
    if state.shared is not None:
        if state.signature is None or identity(state.shared) != state.signature:
            return source, None
        path = state.shared
    if state.inputs == tuple(scene_source_inputs(path, formats)):
        return path, state.clock
    return source, None


def verified_frame_store(inputs, size):
    """Allow a headerless transport only for the verified whole-clip raw CFR source."""
    state = _UPLOAD.get()
    return (state is not None and state.shared is not None and state.inputs == tuple(inputs)
            and state.shared_size == tuple(size) and state.signature is not None
            and identity(state.shared) == state.signature)
