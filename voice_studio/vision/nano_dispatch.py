"""Choose an ordered NanoDet lane from measured input-to-detections latency."""
from concurrent.futures import ThreadPoolExecutor
from statistics import median
from threading import local
from time import perf_counter
import os

import numpy as np

from voice_studio.core import container_sdk
from voice_studio.vision.nano_endpoint import MODES
from voice_studio.vision.scene_objects import DetectorInputScratch, SIDE, primary_views


def requested():
    """Respect explicit device restrictions and the manager's memory budget."""
    mode = os.getenv("AG_MEDIA_TEMPORAL")
    if mode in MODES and not container_sdk.allowed():
        return False
    if mode not in ("full-auto", "full-gpu", *MODES) or os.getenv("AG_MEDIA_PILOT_DEVICE", "auto") != "auto":
        return False
    from voice_studio.model_manager import MANAGER
    return MANAGER.plan().gpu


def detections(prepared):
    """Compare final class, ordered boxes, scores and proposal flags for each view."""
    return [[(threshold, hits) for _, threshold, hits in group] for group in prepared]


class ParallelCPU:
    """Reference lane with one private model and OpenCV scratch space per worker."""

    def __init__(self, detector, width):
        """Create a bounded pool; loading weights is deferred to the first task."""
        self.pool = ThreadPoolExecutor(max_workers=width, thread_name_prefix="nano-reference")
        self.base = detector
        self.state = local()

    def _prepare(self, entry):
        """Leave frames without an object request for their original consumer."""
        if entry[2] is None:
            return []
        if not hasattr(self.state, "detector"):
            self.state.detector = self.base.fork()
        return self.state.detector.prepare_views(*entry)

    def __call__(self, entries):
        """Wait for all requested detections in input order."""
        return list(self.pool.map(self._prepare, entries))

    def close(self):
        """Join workers even on early termination of the scene stream."""
        self.pool.shutdown(cancel_futures=True)


class BatchedGPU:
    """Pack consecutive primary views, including tiles, without mixing postprocessing."""

    def __init__(self, detector, size, width):
        """Keep GPU weights and input slots for one scene, isolated from tracking."""
        from voice_studio.vision.nano_gpu import NanoGPU
        self.net = NanoGPU(detector.weights)
        self.base = detector
        self.pool = ThreadPoolExecutor(max_workers=width, thread_name_prefix="nano-decode")
        self.state = local()
        self.scratch = DetectorInputScratch()
        self.buffer = np.empty((size, 3, SIDE, SIDE), np.float32)
        self.calls = self.retries = 0

    def close(self):
        """Release all per-thread OpenCV decoders before returning to Studio."""
        self.pool.shutdown(cancel_futures=True)

    def _decode(self, item):
        """Check numerically ambiguous boxes with a thread-private reference model."""
        index, view, threshold, data, heads = item
        if not hasattr(self.state, "decoder"):
            self.state.decoder = self.base.fork()
        decoder = self.state.decoder
        retries = 0

        def count_retry():
            """Count only the reference calls requested by this view."""
            nonlocal retries
            retries += 1

        hits = decoder.decode_view(heads, view, False, threshold, graph_input=data, on_retry=count_retry)
        return index, (view, threshold, hits), retries

    def __call__(self, entries):
        """Process one true NCHW batch at a time, including a shorter final batch."""
        prepared = [[] for _ in entries]
        views = []
        for index, (image, sectors, threshold) in enumerate(entries):
            if threshold is not None:
                for view in primary_views(image, sectors):
                    views.append((index, view, threshold))
        for start in range(0, len(views), len(self.buffer)):
            group = views[start:start + len(self.buffer)]
            data = self.buffer[:len(group)]
            for slot, (_, view, _) in zip(data, group, strict=True):
                h, w = view.shape[:2]
                self.scratch.prepare(view, (SIDE-w)//2, (SIDE-h)//2, target=slot)
            outputs = self.net.heads(data)
            self.calls += 1
            jobs = [(index, view, threshold, data[j:j+1], [head[j:j+1] for head in outputs])
                    for j, (index, view, threshold) in enumerate(group)]
            for index, result, retries in self.pool.map(self._decode, jobs):
                prepared[index].append(result)
                self.retries += retries
        return prepared


def timed(lane, entries):
    """Include preprocessing, transfer, synchronization, NMS and any reference retries."""
    start = perf_counter()
    result = lane(entries)
    return result, (perf_counter()-start)*1000


class Selector:
    """Calibrate on real frames, using CPU during calibration and on any failed audit."""

    def __init__(self, cpu, gpu, total, setup_ms, forced=False):
        """Ignore first-use compilation in the steady-state estimate, count it for cold runs."""
        self.cpu, self.gpu = cpu, gpu
        self.mode = "calibrate"
        self.total, self.setup_ms, self.forced = total, setup_ms, forced
        self.observed = self.checked = self.batches = 0
        self.cpu_ms, self.gpu_ms = [], []
        self.reason = ""
        self.cache_key = None

    def __call__(self, entries):
        """Never return a known-bad batch; periodically retest both quality and speed."""
        count = sum(e[2] is not None for e in entries)
        if not count or self.mode == "cpu":
            return self.cpu(entries)
        self.observed += count
        self.batches += 1
        audit = self.mode == "calibrate" or self.batches % 16 == 0
        expected = None
        if audit and self.batches % 2:
            expected, cpu_ms = timed(self.cpu, entries)
        try:
            actual, gpu_ms = timed(self.gpu, entries)
        except Exception as exc:
            # Backends report device loss and unsupported operators with different exceptions.
            self.mode, self.reason = "cpu", type(exc).__name__
            return expected if expected is not None else self.cpu(entries)
        if not audit:
            return actual
        if expected is None:
            expected, cpu_ms = timed(self.cpu, entries)
        self.checked += count
        if detections(expected) != detections(actual):
            self.mode, self.reason = "cpu", "mismatch"
        elif self.batches == 1:
            self.setup_ms += gpu_ms
            if self.forced:
                self.mode = "gpu"
        else:
            self.cpu_ms.append(cpu_ms/count)
            self.gpu_ms.append(gpu_ms/count)
            if len(self.cpu_ms) >= 3 and not self.forced:
                self._choose()
        return expected

    def _choose(self):
        """Require a 5% win and enough remaining work to cover cold GPU initialization."""
        cpu, gpu = median(self.cpu_ms[-3:]), median(self.gpu_ms[-3:])
        if gpu >= .95*cpu:
            self.mode, self.reason = "cpu", "latency"
        elif self.mode == "calibrate" and (self.total-self.observed)*(cpu-gpu) <= self.setup_ms:
            self.mode, self.reason = "cpu", "startup"
        else:
            self.mode = "gpu"

    def stats(self):
        """Return only aggregate timing and parity data, never image content."""
        return dict(selected=self.mode, reason=self.reason, checked=self.checked,
                    setup_ms=self.setup_ms, cpu_ms=self.cpu_ms, gpu_ms=self.gpu_ms)


def open_lane(detector, width, size, total):
    """Fail closed to the stock scheduler if optional providers cannot initialize."""
    from voice_studio.inference_pilot import event
    mode = os.getenv("AG_MEDIA_TEMPORAL")
    forced = mode in ("full-gpu", "resident-gpu", "resident-hybrid")
    if not requested() or (not forced and total < 5*size):
        return None
    key = None
    if not forced and mode not in MODES:
        from voice_studio.vision import nano_cooldown
        try:
            key = nano_cooldown.signature(detector, width, size)
        except OSError:
            return None
        if nano_cooldown.cooling(key, total):
            event("nano_full_cooldown", selected="cpu", frames=total)
            return None
    start = perf_counter()
    try:
        if mode in MODES:
            from pathlib import Path
            from voice_studio.vision.nano_remote import ResidentGPU
            directory = Path(os.environ["AG_MEDIA_GPU_SOCKET_DIR"])
            gpu = ResidentGPU(detector, size, width, directory, hybrid=mode == "resident-hybrid")
        else:
            gpu = BatchedGPU(detector, size, width)
    except Exception as exc:
        event("nano_full_unavailable", reason=type(exc).__name__)
        return None
    lane = Selector(ParallelCPU(detector, width), gpu, total, (perf_counter()-start)*1000, forced)
    lane.cache_key = key
    return lane


def finish_lane(lane):
    """Report the actual provider and rechecks once all pending batches have joined."""
    from voice_studio.inference_pilot import event
    lane.cpu.close()
    lane.gpu.close()
    if lane.cache_key and lane.reason in ("latency", "startup"):
        from voice_studio.vision import nano_cooldown
        nano_cooldown.save(lane.cache_key, lane.total)
    if hasattr(lane.gpu, "info"):
        event("nano_resident", **lane.gpu.info)
        backend = lane.gpu.backend
    else:
        backend = lane.gpu.net.backend
    event("nano_full", backend=backend, calls=lane.gpu.calls,
          retries=lane.gpu.retries, **lane.stats())
