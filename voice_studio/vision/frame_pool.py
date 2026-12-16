"""Reuse original BGR samples inside one scene worker without mixing video requests."""
from collections import OrderedDict
from concurrent.futures import Future
from contextlib import contextmanager
from contextvars import ContextVar
import os
from pathlib import Path
from threading import Lock

from voice_studio import inference_pilot
from voice_studio.core import host_limits
from voice_studio.core.media_resources import resource_override

_CURRENT = ContextVar("scene_frame_pool", default=None)
MAX_FRAMES = 128
MAX_MIB = 96


def byte_limit():
    """Reserve at most 1/64 of available memory, subject to job and pool ceilings."""
    if not inference_pilot.enabled() or os.getenv("AG_MEDIA_FRAME_POOL_MIB") == "0":
        return 0
    total, available = host_limits.memory()
    job = resource_override("VOICE_MEMORY_MIB", min(total, available))
    if job < 1024:
        return 0
    return resource_override("AG_MEDIA_FRAME_POOL_MIB", min(MAX_MIB, job // 64)) * 1024 ** 2


def _identity(path):
    """Replacements, edits and unavailable files never match an older sample."""
    try:
        stat = path.stat()
    except OSError:
        return None
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _decode(path, decoder=None):
    """Keep OpenCV's exact color conversion and failure semantics when sharing is off."""
    if decoder is None:
        import cv2 as decoder
    return decoder.imread(str(path))


class SceneFrames:
    """Bound retained BGR arrays; active consumers keep valid references after eviction."""

    def __init__(self, folder, limit):
        """Use the scene's private directory and a byte ceiling, never global frame numbers."""
        self.folder = Path(folder)
        self.limit = limit
        self.lock = Lock()
        self.closed = False
        self.prefix = {}
        self.prefix_bytes = 0
        self.ready = OrderedDict()
        self.pending = {}
        self.retained = self.peak = 0
        self.hits = self.misses = self.joined = self.evictions = 0

    def _retain(self, key, image):
        """Reserve half for repeated scans and half for adjacent producer/consumer work."""
        with self.lock:
            if self.closed or image.nbytes > self.limit - self.prefix_bytes:
                return
            # A pure LRU misses every frame if a forward scan exceeds the cache
            # by even one slot. Preserve a bounded prefix across complete rescans.
            if (not self.ready and self.prefix_bytes + image.nbytes <= self.limit // 2
                    and len(self.prefix) < MAX_FRAMES // 2):
                self.prefix[key] = image
                self.prefix_bytes += image.nbytes
            else:
                while (self.retained + image.nbytes > self.limit
                       or len(self.ready) + len(self.prefix) >= MAX_FRAMES):
                    _, retired = self.ready.popitem(last=False)
                    self.retained -= retired.nbytes
                    self.evictions += 1
                self.ready[key] = image
            self.retained += image.nbytes
            self.peak = max(self.peak, self.retained)

    def read(self, path, decoder=None):
        """Coalesce concurrent reads of one JPEG while different samples decode in parallel."""
        path = Path(path)
        if self.closed or path.parent != self.folder or path.suffix != ".jpg" or not path.stem.isdecimal():
            return _decode(path, decoder)
        stamp = _identity(path)
        if stamp is None:
            return _decode(path, decoder)
        key = path, stamp
        with self.lock:
            if key in self.prefix:
                self.hits += 1
                return self.prefix[key]
            if key in self.ready:
                self.hits += 1
                self.ready.move_to_end(key)
                return self.ready[key]
            future = self.pending.get(key)
            owner = future is None
            if owner:
                self.misses += 1
                self.pending[key] = future = Future()
            else:
                self.joined += 1
        if not owner:
            return future.result()
        try:
            image = _decode(path, decoder)
            if image is not None:
                image.setflags(write=False)
                if _identity(path) == stamp:
                    self._retain(key, image)
            future.set_result(image)
            return image
        except BaseException as exc:
            # Wake every waiting consumer even on cancellation; failed reads are retryable.
            future.set_exception(exc)
            raise
        finally:
            with self.lock:
                del self.pending[key]

    def finish(self):
        """Drop ownership after worker joins, including cancellation of the scene."""
        with self.lock:
            self.closed = True
            self.prefix.clear()
            self.prefix_bytes = 0
            self.ready.clear()
            self.retained = 0
        inference_pilot.event("scene_frame_pool", hits=self.hits, misses=self.misses,
                              joined=self.joined, evictions=self.evictions,
                              peak_bytes=self.peak, limit_bytes=self.limit)


@contextmanager
def scene_frame_scope(folder):
    """Share pixels only for this scene and its bound worker threads."""
    limit = byte_limit()
    pool = SceneFrames(folder, limit) if limit else None
    token = _CURRENT.set(pool)
    try:
        yield pool
    finally:
        _CURRENT.reset(token)
        if pool is not None:
            pool.finish()


def frame_reader():
    """Capture the current reader explicitly before submitting work to a thread pool."""
    pool = _CURRENT.get()
    return pool.read if pool is not None else _decode


def read_frame(path, decoder=None):
    """Return the scene's full-color sample. Treat it and all crop views as read-only."""
    return frame_reader()(path, decoder)
