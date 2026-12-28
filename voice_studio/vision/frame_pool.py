"""Reuse original BGR samples inside one scene worker without mixing video requests."""
from collections import OrderedDict
from concurrent.futures import Future
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
import os
from pathlib import Path
from threading import Lock

from voice_studio.core import container_sdk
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
    limit = resource_override("AG_MEDIA_FRAME_POOL_MIB", min(MAX_MIB, job // 64))
    if os.getenv("AG_DAG_RSS_MIB"):
        from voice_studio.stream_resources import frame_limit
        limit = frame_limit(limit)
    return limit * 1024 ** 2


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

    def __init__(self, folder, limit, *, single_pass=False):
        """Use the scene's private directory and a byte ceiling, never global frame numbers."""
        self.folder = Path(folder)
        from voice_studio.vision.scene.frame_pages import open_pages
        self.pages = None if single_pass or not limit else open_pages(self.folder)
        self.single_pass = single_pass
        self.subfolders = set()
        if os.getenv("AG_DAG_MODEL_VIEWS") == "1" and not single_pass:
            self.subfolders = {self.folder / name for name in (
                "screen-dense", "screen-state-gap", "screen-native", "screen-small-controls", "graphic-ui"
            )}
        self.dag = None if single_pass else _buffers(limit)
        self.limit = limit - self.dag.reserved if self.dag else limit
        self.sources = {}
        self.sequence = 0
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
            if (not self.single_pass and not self.ready and self.prefix_bytes + image.nbytes <= self.limit // 2
                    and len(self.prefix) < MAX_FRAMES // 2):
                self.prefix[key] = image
                self.prefix_bytes += image.nbytes
            else:
                while ((self.single_pass and self.ready)
                       or self.retained + image.nbytes > self.limit
                       or len(self.ready) + len(self.prefix) >= MAX_FRAMES):
                    _, retired = self.ready.popitem(last=False)
                    self.retained -= retired.nbytes
                    self.sources.pop(id(retired), None)
                    self.evictions += 1
                self.ready[key] = image
            if self.dag and self.dag.shared:
                # Only resident, immutable decodes get a key. Never reuse an array address
                # as the operation identity after eviction or a replacement of the JPEG.
                self.sequence += 1
                self.sources[id(image)] = self.sequence
            self.retained += image.nbytes
            self.peak = max(self.peak, self.retained)

    def read(self, path, decoder=None):
        """Coalesce concurrent reads of one JPEG while different samples decode in parallel."""
        path = Path(path)
        primary = path.parent == self.folder and (path.suffix == ".jpg" or
                                                   (self.single_pass and path.suffix == ".png"))
        panel = path.parent in self.subfolders and path.suffix in {".jpg", ".png"}
        if self.closed or not (primary or panel) or not path.stem.isdecimal():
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
            if self.pages is not None and primary and (decoder is None or hasattr(decoder, "imdecode")):
                if decoder is None:
                    import cv2 as decoder
                image = self.pages.decode(path, decoder)
            else:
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
            self.sources.clear()
            self.retained = 0
        if self.pages is not None:
            self.pages.report()
        if self.dag:
            self.dag.finish(self.peak, self.limit)
        name = "model_frame_pool" if self.single_pass else "scene_frame_pool"
        inference_pilot.event(name, hits=self.hits, misses=self.misses,
                              joined=self.joined, evictions=self.evictions,
                              peak_bytes=self.peak, limit_bytes=self.limit)


@contextmanager
def scene_frame_scope(folder, *, single_pass=False):
    """Share within a worker. Proxy, motion and geometry use independent short windows."""
    if single_pass:
        limit = min(byte_limit(), 4 << 20) if os.getenv("AG_DAG_MODEL_VIEWS") == "1" else 0
    else:
        limit = byte_limit()
    pool = SceneFrames(folder, limit, single_pass=single_pass) if limit else None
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

def _buffers(limit):
    """Carve opt-in SDK memory from the scene budget, including simultaneous use."""
    pool = os.getenv("AG_DAG_POOL") == "1"
    share = os.getenv("AG_DAG_SHARE") == "1"
    if not container_sdk.allowed() or not (pool or share) or not inference_pilot.enabled() or limit < 1024 ** 2:
        return None
    try:
        from ag_container.buffer_pool import BufferPool, SharedTransforms
    except ImportError:
        inference_pilot.event("scene_dag_unavailable", reason="sdk")
        return None
    return _SceneBuffers(BufferPool(min(limit // 4, 8 << 20) if pool else 0),
                         SharedTransforms(min(limit // 4, 12 << 20) if share else 0))


class _SceneBuffers:
    """Keep temporary writes separate from immutable results held across consumers."""

    def __init__(self, scratch, transforms):
        """Divide the old frame ceiling between JPEGs, scratch and shared results."""
        self.scratch = scratch
        self.transforms = transforms
        self.shared = bool(transforms.limit)
        self.reserved = scratch.limit + transforms.limit

    def finish(self, frame_peak, frame_limit):
        """Drop idle storage and report owned payloads, excluding consumer references."""
        scratch, shared = self.scratch, self.transforms
        scratch.close()
        shared.close()
        inference_pilot.event("scene_dag_buffers", pool=bool(scratch.limit), share=self.shared,
                              created=scratch.created, reused=scratch.reused, bypassed=scratch.bypassed,
                              tensor_reused=scratch.reuse_by_kind.get("f", 0),
                              gray_reused=scratch.reuse_by_kind.get("u", 0),
                              active=scratch.active, scratch_peak=scratch.peak, shared_peak=shared.peak,
                              hits=shared.hits, joined=shared.joined, computed=shared.computed,
                              frame_peak=frame_peak, limit_bytes=self.reserved + frame_limit,
                              retained_bytes=scratch.used + shared.used)


def scratch_lease(shape, dtype):
    """Yield exclusive temporary storage, or None to use a lane's original scratch."""
    scene = _CURRENT.get()
    if scene and scene.dag and scene.dag.scratch.limit:
        return scene.dag.scratch.lease(shape, dtype)
    return nullcontext(None)


def bind_frames(function):
    """Propagate only scene frame ownership into concurrent preparation lanes."""
    scene = _CURRENT.get()
    if not scene or not scene.dag:
        return function

    def prepare(*args):
        """Leave worker context clean on cancellation and OpenCV errors."""
        token = _CURRENT.set(scene)
        try:
            return function(*args)
        finally:
            _CURRENT.reset(token)

    return prepare


def _shared_view(image, operation, compute):
    """Identify a crop by its registered decode, layout, offset and transform parameters."""
    scene = _CURRENT.get()
    if not scene or not scene.dag or not scene.dag.shared or image.flags.writeable:
        return None
    # Mapped roots own a buffer rather than another ndarray.
    owner = image
    while hasattr(owner.base, "flags"):
        owner = owner.base
    with scene.lock:
        source = scene.sources.get(id(owner))
    if source is None or owner.flags.writeable:
        return None
    offset = image.ctypes.data - owner.ctypes.data
    key = source, offset, image.shape, image.strides, image.dtype.str, operation
    return scene.dag.transforms.run(key, compute)


def gray_frame(image, cv2):
    """Share exact BGR-to-gray pixels across OCR and graphics, never a mutable destination."""
    gray = _shared_view(image, ("gray", cv2.COLOR_BGR2GRAY), lambda: cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    if gray is not None:
        return gray
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


@contextmanager
def gray_lease(image, cv2, fallback):
    """Keep the OCR input alive until its thumbnail is complete, sharing only immutable results."""
    gray = _shared_view(image, ("gray", cv2.COLOR_BGR2GRAY), lambda: cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    if gray is not None:
        yield gray
        return
    shape = image.shape[:2]
    with scratch_lease(shape, "uint8") as target:
        if target is None:
            target = fallback(shape)
        yield cv2.cvtColor(image, cv2.COLOR_BGR2GRAY, dst=target)


def resized_frame(image, size, cv2):
    """Share exact linear resize across detector lanes, people and motion consumers."""
    def resize():
        """Preserve the original OpenCV default interpolation and rounding."""
        return cv2.resize(image, size)

    output = _shared_view(image, ("resize", size, cv2.INTER_LINEAR), resize)
    return resize() if output is None else output
