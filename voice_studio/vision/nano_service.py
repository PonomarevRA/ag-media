"""Resident NanoDet inference. One binary request holds up to eight resized BGR views."""
import json
import os
from pathlib import Path
from struct import Struct
import sys
from time import perf_counter, process_time

import numpy as np

from voice_studio.vision.scene_objects import DetectorInputScratch, SIDE
from voice_studio.vision.portable_nano import MODEL_SHA

VIEW = Struct("!HHd")
LIMIT = 8


def encode_views(group):
    """Send compact BGR pixels, retaining the source order and no media filenames."""
    if not 1 <= len(group) <= LIMIT:
        raise ValueError("Expected 1..8 views")
    parts = [bytes([len(group)])]
    for _, view, threshold in group:
        if view.dtype != np.uint8 or view.ndim != 3 or view.shape[2] != 3:
            raise ValueError("Expected BGR uint8")
        h, w = view.shape[:2]
        if not (1 <= h <= SIDE and 1 <= w <= SIDE and 0 <= threshold <= 1):
            raise ValueError("Invalid view or threshold")
        parts.extend((VIEW.pack(h, w, threshold), memoryview(np.ascontiguousarray(view))))
    return b"".join(parts)


def read_views(message, scratch, buffer):
    """Validate every byte count and write directly into persistent normalization slots."""
    if not message or not 1 <= message[0] <= len(buffer):
        raise ValueError("Invalid batch size")
    offset = 1
    thresholds = []
    for i in range(message[0]):
        if offset + VIEW.size > len(message):
            raise ValueError("Short view header")
        h, w, score = VIEW.unpack_from(message, offset)
        offset += VIEW.size
        size = h*w*3
        if not (1 <= h <= SIDE and 1 <= w <= SIDE and 0 <= score <= 1 and offset+size <= len(message)):
            raise ValueError("Invalid view payload")
        image = np.frombuffer(message, np.uint8, size, offset).reshape(h, w, 3)
        scratch.prepare(image, (SIDE-w)//2, (SIDE-h)//2, target=buffer[i])
        thresholds.append(score)
        offset += size
    if offset != len(message):
        raise ValueError("Trailing bytes")
    return buffer[:len(thresholds)], thresholds


def _json(value):
    """Only bounded primitive counters and candidates leave the GPU process."""
    return json.dumps(value, separators=(",", ":"), allow_nan=False).encode()


class Handler:
    """Retain weights and allocation pools, never authorize temporal reuse across clips."""

    def __init__(self, weights, *, shared=None):
        """Qualify the pinned model on the accelerator before accepting clients."""
        from voice_studio.vision.nano_gpu import NanoGPU
        from voice_studio.vision.nano_outputs import GPUOutputs
        self.weights = weights
        if shared is None:
            self.net = NanoGPU(weights)
            self.outputs = GPUOutputs()
            self.buffer = np.empty((LIMIT, 3, SIDE, SIDE), np.float32)
        else:
            # Only the service's single dispatch thread may borrow these slots.
            self.net, self.outputs, self.buffer = shared.net, shared.outputs, shared.buffer
        self.scratch = DetectorInputScratch()
        self.hybrid = None
        self.preloaded = False
        self.number = 0
        self.current = None

    def _begin(self, hybrid):
        """Start each logical request with a fresh frontier, retaining only timing history."""
        if hybrid and self.hybrid is None:
            from voice_studio.vision.nano_hybrid import HybridGPU
            self.hybrid = HybridGPU(self.net, self.weights)
        if self.hybrid is not None:
            self.hybrid.reset()
        self.number += 1
        self.current = self.hybrid if hybrid else self.net
        self.before = self.hybrid.stats() if hybrid else {}
        self.frames = self.batches = self.gpu_ms = 0
        self.cpu_start = process_time()
        return _json(dict(pid=os.getpid(), session=self.number, model=MODEL_SHA, backend=self.net.backend,
                          preloaded=self.preloaded))

    def _end(self):
        """Return counters scoped to this clip, including CPU time outside the caller."""
        import resource
        stats = {}
        if self.current is self.hybrid:
            for key, value in self.hybrid.stats().items():
                stats[key] = value-self.before[key] if type(value) is int else value
            self.hybrid.reset()
        self.current = None
        self.buffer.fill(0)
        self.scratch = DetectorInputScratch()
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return _json(dict(frames=self.frames, batches=self.batches, output=self.outputs.backend,
                          gpu_wall_ms=self.gpu_ms, process_cpu_s=process_time()-self.cpu_start,
                          lifetime_peak_mib=rss/(1024**2 if sys.platform == "darwin" else 1024),
                          hybrid=stats))

    def __call__(self, message):
        """Run only the installed graph. Clients cannot supply paths, weights or code."""
        if message == b"warm":
            if self.number or self.preloaded:
                return b"ready"
            self.buffer.fill(0)
            self.outputs.decode(self.net.packed(self.buffer), [.32]*LIMIT)
            self.preloaded = True
            return b"ready"
        if message in (b"full", b"hybrid"):
            return self._begin(message == b"hybrid")
        if self.current is None:
            raise ValueError("Begin a session first")
        if message == b"end":
            return self._end()
        batch, thresholds = read_views(message, self.scratch, self.buffer)
        start = perf_counter()
        results = self.outputs.decode(self.current.packed(batch), thresholds)
        self.gpu_ms += (perf_counter()-start)*1000
        self.frames += len(batch)
        self.batches += 1
        return _json(results)


def run_server(directory, weights):
    """Keep one GPU owner and optionally group requests from independent connections."""
    from ag_container.resident import serve
    from voice_studio.inference_pilot import idle_seconds
    import cv2
    cv2.setNumThreads(1)
    owner = Handler(weights)
    if os.getenv("AG_MEDIA_GPU_BATCH") == "1":
        from voice_studio.vision.nano_batch import run_batched
        run_batched(directory, owner, idle_seconds())
    else:
        serve(directory, owner, idle_seconds=idle_seconds())


def preload(directory, weights):
    """Initiate the service using the exact same worker paths as scene inference."""
    from ag_container.resident import connect_or_start
    from voice_studio.core.worker_process import worker_command
    command = worker_command(sys.executable, "voice_studio.vision.nano_service", directory, weights)
    client = connect_or_start(directory, command)
    try:
        if client.request(b"warm") != b"ready":
            raise ValueError("Warm-up failed")
    finally:
        client.close()


if __name__ == "__main__":
    entry = preload if sys.argv[3:] == ["preload"] else run_server
    entry(Path(sys.argv[1]), Path(sys.argv[2]))
