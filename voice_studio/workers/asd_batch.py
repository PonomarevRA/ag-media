"""Bounded Light-ASD track transport and private resident FP32 device service."""
import os
from pathlib import Path
from struct import Struct
import sys
from time import perf_counter

import numpy as np

from voice_studio import inference_pilot as policy, service_pool
from voice_studio.core.worker_process import worker_command
from voice_studio.model_manager import MANAGER

DIGEST = "d44bc3ea7baa8e0946fa3921311714a630ed8b90a1928fab0dbe30d918909317"
LIMIT = 320
PIXELS = 112 * 112
STRIDE = PIXELS + 4 * 13 * 4
REQUEST = Struct("!4sH")
REPLY = Struct("!4sIQHBBdd")
MAGIC = b"ASD2"
MARGIN = 1e-5


def encode(video, audio):
    """Transmit only the crop and four aligned FP32 MFCC rows per frame."""
    n = len(video)
    if (not 2 <= n <= LIMIT or video.dtype != np.uint8 or video.shape != (n, 112, 112)
            or audio.shape != (4*n, 13) or not np.isfinite(audio).all()):
        raise ValueError("Invalid Light-ASD input")
    return b"".join((REQUEST.pack(MAGIC, n), np.ascontiguousarray(video),
                     np.ascontiguousarray(audio, dtype="<f4")))


def decode(data):
    """Reject truncated, oversized and non-finite requests before using the model."""
    if len(data) < REQUEST.size:
        raise ValueError("Short track")
    magic, n = REQUEST.unpack_from(data)
    if magic != MAGIC or not 2 <= n <= LIMIT or len(data) != REQUEST.size + n*STRIDE:
        raise ValueError("Invalid track size")
    pixels = np.frombuffer(data, np.uint8, n*PIXELS, REQUEST.size)
    audio = np.frombuffer(data, "<f4", 4*n*13, REQUEST.size + n*PIXELS)
    if not np.isfinite(audio).all():
        raise ValueError("Invalid MFCC values")
    return pixels.reshape(n, 112, 112), audio.reshape(4*n, 13)


class Dispatcher:
    """Run one model invocation on the valid requests in arrival order."""

    def __init__(self, scorer, startup_ms=0.0):
        """Bind the process-local model without storing any per-clip track history."""
        self.scorer = scorer
        self.startup_ms = startup_ms
        self.group = 0

    def __call__(self, group):
        """Restore response boundaries and isolate any malformed view."""
        rows = [None] * len(group)
        indices, tracks = [], []
        for index, (_, data) in enumerate(group):
            try:
                tracks.append(decode(data))
                indices.append(index)
            except ValueError:
                continue
        if not tracks:
            return rows
        start = perf_counter()
        self.group += 1
        scores = self.scorer.score(tracks)
        elapsed = (perf_counter() - start)*1000
        for i, (video, _), values in zip(indices, tracks, scores, strict=True):
            if values.shape != (len(video),) or not np.isfinite(values).all():
                continue
            header = REPLY.pack(MAGIC, os.getpid(), self.group, len(video), len(tracks),
                                self.scorer.merged, elapsed, self.startup_ms)
            rows[i] = header + values.astype("<f8", copy=False).tobytes()
        return rows


def serve(directory, path, device):
    """Qualify model and accelerator once, before accepting any connection."""
    started = perf_counter()
    from ag_container.resident_batch import serve_batched
    from voice_studio.workers.asd_tensor import TensorScorer
    from voice_studio.workers.light_asd_worker import load_model
    if policy.digest(path) != DIGEST or not MANAGER.plan().gpu:
        raise ValueError("Unexpected ASD model or device budget")
    model, head = load_model(path)
    scorer = TensorScorer(model, head, device)
    scorer.qualify(model, head, MARGIN)
    dispatcher = Dispatcher(scorer, (perf_counter() - started) * 1000)
    serve_batched(directory, dispatcher, new_session=object, cost=lambda _, data: 1,
                  capacity=4, max_clients=4, max_bytes=REQUEST.size + LIMIT*STRIDE,
                  window_seconds=.003, idle_seconds=policy.idle_seconds())


def parse(data, count):
    """Require a complete finite vector of logits for this track."""
    if len(data) != REPLY.size + count*8:
        raise ValueError("Invalid ASD response length")
    magic, pid, group, n, clients, merged, elapsed, startup = REPLY.unpack_from(data)
    values = np.frombuffer(data, "<f8", n, REPLY.size)
    if (magic != MAGIC or n != count or not 1 <= clients <= 4 or not np.isfinite(values).all()
            or not group or not np.isfinite([elapsed, startup]).all() or min(elapsed, startup) < 0):
        raise ValueError("Invalid ASD response")
    # Deduplicate by (pid, group) for service times and by pid for model startup.
    return values, dict(pid=pid, group=group, frames=n, clients=clients, merged=merged,
                        gpu_ms=round(elapsed, 2), startup_ms=round(startup, 2))


def uncertain(values, ranges):
    """Retry on CPU near a speech decision, a rounded cue mean or a photo tie."""
    if np.any(np.abs(values) <= MARGIN):
        return True
    for start, end in ranges:
        part = values[max(0, start):min(len(values), end)]
        if not len(part):
            continue
        mean = float(np.mean(part))
        if round(mean - MARGIN, 3) != round(mean + MARGIN, 3):
            return True
        if len(part) > 1:
            second, first = np.partition(part, -2)[-2:]
            if first >= 0 and first - second <= 2*MARGIN:
                return True
    return False


class BatchRoute:
    """Try an optional resident accelerator before the existing calibrated local path."""

    def __init__(self, device, path):
        """Separate incompatible profiles and keep model paths off the wire."""
        self.device = device
        self.folder = service_pool.directory("asd", f"asd2-{DIGEST}-{device}")
        self.command = worker_command(sys.executable, "voice_studio.workers.asd_batch",
                                      self.folder, path, device)
        self.failed = False
        self.client = None

    def close(self):
        """Release the connection on every window exit, including a cancelled upload."""
        if self.client is not None:
            self.client.close()
            self.client = None

    def attempt(self, video, audio, ranges=()):
        """Fail closed on a transport error. Recheck only uncertain tracks locally."""
        if self.failed or not MANAGER.plan().gpu:
            return None
        started = perf_counter()
        try:
            from ag_container.resident import connect_or_start
            packet = encode(video, audio)
            connect_ms = 0.0
            if self.client is None:
                connecting = perf_counter()
                self.client = connect_or_start(self.folder, self.command, timeout=15)
                connect_ms = (perf_counter() - connecting) * 1000
            values, stats = parse(self.client.request(packet), len(video))
        except (OSError, ImportError, RuntimeError, ValueError) as exc:
            self.failed = True
            self.close()
            policy.event("asd_batch", status="fallback", reason=type(exc).__name__)
            return None
        retry = uncertain(values, ranges)
        policy.event("asd_batch", status="retry" if retry else "ok", device=self.device,
                     connect_ms=round(connect_ms, 2), wall_ms=round((perf_counter() - started)*1000, 2), **stats)
        return None if retry else values


def select(compute, weights):
    """Respect explicit CPU overrides and accept only the pinned checkpoint."""
    choice = os.getenv("AG_MEDIA_ASD_DEVICE", "auto")
    if (not service_pool.enabled("asd") or choice in ("cpu", "cpu-shared")
            or os.getenv("AG_MEDIA_PILOT_DEVICE", "auto") != "auto" or not MANAGER.plan().gpu):
        return None
    try:
        path = Path(weights).resolve(strict=True)
        if policy.digest(path) != DIGEST:
            return None
        device = next(iter(compute.devices()), None) if choice == "auto" else compute.adapter(choice)
        if device and (device == "mps" or device.startswith(("cuda:", "xpu:"))):
            return BatchRoute(device, path)
    except compute.FAILURES as exc:
        policy.event("asd_batch", status="fallback", reason=type(exc).__name__)
    return None


def preload(compute, weights):
    """Use the SDK startup lock across lanes and release the probe before scoring."""
    route = select(compute, weights)
    if route is None:
        return
    started = perf_counter()
    try:
        from ag_container.resident import connect_or_start
        client = connect_or_start(route.folder, route.command, timeout=15)
        client.close()
        policy.event("asd_service_ready", elapsed_ms=round((perf_counter() - started) * 1000))
    except (OSError, ImportError, RuntimeError, ValueError) as exc:
        # A speculative miss does not disable the foreground path.
        policy.event("asd_service_miss", reason=type(exc).__name__)


if __name__ == "__main__":
    serve(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
