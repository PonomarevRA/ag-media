"""Bridge ordered v9 Metal updates at ONNX tensor 439 to a batched MPS suffix.

One instance belongs to one serialized queue. The default v9 ABI emits NCHW
into a caller-owned CPU buffer. The optional device bridge fuses the channel
shuffle into the last Metal projection and queues the suffix on the same stream.
"""
import os
from time import perf_counter_ns

import numpy as np

from voice_studio.vision.nano_gpu import MAX_BATCH, _check
from voice_studio.vision.nano_metal import ALL, FEATURES, INPUT, TILES, MetalStream, _bucket
from voice_studio.vision.nano_timing import NanoTiming


class HybridGPU:
    """Keep the complete GPU route ready for unsupported or failed hybrid calls."""

    def __init__(self, net, weights):
        """Qualify the native frontier against all predictions of the complete graph."""
        self.net = net
        self.stream = self.maps = self.probe = self.previous = None
        self.device = None
        self.bridge_fallback = ""
        self.fallback = ""
        self.timing = NanoTiming()
        self.counts = dict.fromkeys((
            "batches", "frames", "repeats", "candidates", "tiles", "suffix_batches",
            "bridge_bytes", "diff_ns", "fallback_batches",
            "device_batches", "device_full", "device_partial",
        ), 0)
        if net.backend != "mps":
            self.fallback = "requires_mps"
            return
        if os.getenv("AG_MEDIA_GPU_BRIDGE") == "1":
            try:
                from voice_studio.vision.nano_bridge import DeviceBridge
                self.device = DeviceBridge(weights)
                self.device.qualify(net)
                return
            except (OSError, ValueError, RuntimeError, AttributeError, ImportError, TypeError) as exc:
                # Older torch builds and native libraries can still use the v9 ABI.
                self.device = None
                self.bridge_fallback = type(exc).__name__
        try:
            self.stream = MetalStream(weights)
            self.maps = np.empty((MAX_BATCH, *FEATURES[1:]), np.float32)
            self.probe = np.empty(FEATURES, np.float32)
            self._qualify()
        except (OSError, ValueError, RuntimeError, AttributeError, ImportError) as exc:
            self._disable(exc)

    def _qualify(self):
        """Check a seam edit against a fresh prefix, then validate the GPU continuation."""
        x = np.random.default_rng(1609).standard_normal(INPUT, dtype=np.float32)
        self._submit(x, TILES, self.maps[:1])
        x[0, :, 31, 31] += .25
        changed = self.stream.changed(x)
        if not 0 < changed < TILES:
            raise ValueError("Invalid sparse probe")
        self._submit(x, changed, self.probe)
        self._submit(x, TILES, self.maps[:1])
        if not np.array_equal(self.maps[:1], self.probe):
            raise ValueError("Sparse frontier differs from full v9")
        expected = self.net.packed(x).cpu().numpy()
        actual = self.net.packed_from_features(self.maps[:1]).cpu().numpy()
        if not np.allclose(actual, expected, atol=1e-4, rtol=1e-4):
            raise ValueError("Hybrid suffix failed qualification")

    def _disable(self, error):
        """Invalidate all partial state after a native or MPS failure."""
        self.fallback = type(error).__name__
        self.stream = self.maps = self.probe = self.previous = None

    def reset(self):
        """Force a full prefix next time, retaining weights and per-device timing."""
        self.previous = None
        if self.device is not None:
            self.device.reset()

    def _submit(self, image, count, output):
        """Write the v9 ABI's single frontier copy straight into its batch slot."""
        ids = ALL if count == TILES else self.stream.tiles
        status = self.stream.lib.nano_run(self.stream.ctx, image, ids, count, output)
        if status:
            raise RuntimeError(f"v9 submission failed ({status})")

    def _run(self, image, count, output, mode):
        """Time native submission through the synchronized write to the host buffer."""
        tiles = count if mode == "partial" else TILES
        start = perf_counter_ns()
        self._submit(image, tiles, output)
        self.timing.record(_bucket(count), mode, perf_counter_ns()-start)
        self.counts["tiles"] += tiles
        self.counts["bridge_bytes"] += output.nbytes

    def _encode(self, image, index):
        """Apply exact dirty tiles with halo, retaining only the last logical frontier."""
        count = TILES
        if self.previous is not None:
            start = perf_counter_ns()
            count = self.stream.changed(image)
            self.counts["diff_ns"] += perf_counter_ns()-start
            self.counts["candidates"] += int(0 < count < TILES)
        output = self.maps[index:index+1]
        if count == 0:
            if index != self.previous:
                self.maps[index] = self.maps[self.previous]
            self.counts["repeats"] += 1
        else:
            self.previous = None
            mode = self.timing.plan(_bucket(count))
            if mode == "probe":
                self._run(image, count, self.probe, "partial")
                self._run(image, count, output, "full")
                if not np.array_equal(self.probe, output):
                    raise ValueError("Partial Metal result mismatch")
            else:
                self._run(image, count, output, mode)
        self.previous = index

    def packed(self, batch):
        """Process ordered frames then launch all suffix convolutions as one GPU batch."""
        _check(batch)
        self.counts["batches"] += 1
        self.counts["frames"] += len(batch)
        if self.device is not None:
            try:
                features = self.device.encode(batch, self.counts)
                result = self.net.packed_from_device(features)
                self.counts["device_batches"] += 1
                self.counts["suffix_batches"] += 1
                return result
            except (RuntimeError, ValueError, OSError, TypeError) as exc:
                self.device = None
                self.bridge_fallback = type(exc).__name__
                self._disable(exc)
        if self.stream is not None:
            try:
                data = np.require(batch, requirements=["A", "C"])
                for i in range(len(data)):
                    self._encode(data[i:i+1], i)
                features = self.maps[:len(data)]
                result = self.net.packed_from_features(features)
                self.counts["bridge_bytes"] += features.nbytes
                self.counts["suffix_batches"] += 1
                return result
            except (RuntimeError, ValueError, OSError) as exc:
                # A failed partial submission may have modified persistent GPU maps.
                self._disable(exc)
        self.counts["fallback_batches"] += 1
        return self.net.packed(batch)

    def stats(self):
        """Count host feature transfers and dispatches, excluding setup and GPU-local copies."""
        times = self.timing.stats()
        return dict(active=self.stream is not None or self.device is not None, fallback=self.fallback,
                    device_bridge=self.device is not None, bridge_fallback=self.bridge_fallback,
                    partial_runs=times["timing_partial_runs"] + self.counts["device_partial"],
                    full_runs=times["timing_full_runs"] + self.counts["device_full"],
                    **self.counts, **times)
