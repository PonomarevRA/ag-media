"""FP32 NanoDet prefix for one ordered Metal stream, with a portable ORT tail."""
import ctypes as ct
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter_ns
from weakref import finalize

import numpy as np

from voice_studio.vision.nano_features import (
    CUT, FEATURES, FRONTIER, INPUT, MODEL_SHA, NanoFeatures, _check, _stages,
)
from voice_studio.vision.nano_timing import NanoTiming

NATIVE = Path(__file__).with_name("metal_nano")
TILE_SIDE = 32
TILES = 13 ** 2
ALL = np.arange(TILES, dtype=np.uint32)
ALL.flags.writeable = False


def _bucket(count):
    """Round work up to a sixteenth of the image to limit the number of probes."""
    return (count * 16 + TILES - 1) // TILES


def _filters(content):
    """Only accept audited OIHW convolution pairs, in topological order."""
    if sha256(content).hexdigest() != MODEL_SHA:
        raise ValueError("Unqualified NanoDet graph")
    import onnx

    graph = onnx.load_from_string(content).graph
    params = {tensor.name: tensor for tensor in graph.initializer}
    arrays = []
    for op in graph.node[:CUT]:
        if op.op_type == "Conv":
            for name in op.input[1:]:
                arrays.append(onnx.numpy_helper.to_array(params[name]).ravel())
    weights = np.concatenate(arrays)
    if weights.shape != (7814,) or weights.dtype != np.float32:
        raise ValueError("Invalid NanoDet prefix weights")
    return weights


class MetalStream:
    """Own immutable parameters and persistent device maps until this scene ends."""

    def __init__(self, weights):
        """Load only the locally built provider, binding exact shapes before crossing the ABI."""
        if sys.platform != "darwin":
            raise OSError("Metal requires macOS")
        lib = ct.CDLL(str(NATIVE / "build/libnano.dylib"))
        array = np.ctypeslib.ndpointer
        image = array(np.float32, shape=INPUT, flags="C_CONTIGUOUS, ALIGNED")
        output = array(np.float32, shape=FEATURES, flags="C_CONTIGUOUS, ALIGNED, WRITEABLE")
        ids = array(np.uint32, shape=(TILES,), flags="C_CONTIGUOUS, ALIGNED")
        filters = array(np.float32, shape=(7814,), flags="C_CONTIGUOUS, ALIGNED")
        lib.nano_create.argtypes = [ct.c_char_p, filters, ct.c_int]
        lib.nano_create.restype = ct.c_void_p
        lib.nano_run.argtypes = [ct.c_void_p, image, ids, ct.c_int, output]
        lib.nano_run.restype = ct.c_int
        writable_ids = array(np.uint32, shape=(TILES,), flags="C_CONTIGUOUS, ALIGNED, WRITEABLE")
        lib.nano_changed_169.argtypes = [ct.c_void_p, image, writable_ids]
        lib.nano_changed_169.restype = ct.c_int
        lib.nano_free.argtypes = [ct.c_void_p]
        lib.nano_free.restype = None
        self.lib = lib
        params = _filters(Path(weights).read_bytes())
        self.ctx = lib.nano_create((NATIVE / "prefix.metal").read_bytes(), params, params.size)
        if not self.ctx:
            raise RuntimeError("Could not initialize Metal NanoDet")
        finalize(self, lib.nano_free, self.ctx)
        self.tiles = np.empty_like(ALL)

    def changed(self, data):
        """Compare exact normalized pixels with each tile's input halo in shared storage."""
        count = self.lib.nano_changed_169(self.ctx, data, self.tiles)
        if not 0 <= count <= TILES:
            raise RuntimeError("Invalid change set")
        return count

    def run(self, data, count=TILES):
        """Submit all selected tiles together. Detach the frontier for overlapping CPU work."""
        result = np.empty(FEATURES, np.float32)
        status = self.lib.nano_run(self.ctx, data, ALL if count == TILES else self.tiles, count, result)
        if status:
            raise RuntimeError(f"Metal NanoDet submission failed ({status})")
        _check(result, FEATURES)
        result.flags.writeable = False
        return result


class MetalFeatures(NanoFeatures):
    """Choose one full or sparse dispatch per stage. No CPU copies of intermediate maps."""

    def __init__(self, weights, *, threads=1):
        """Check this GPU against the pinned ORT prefix before consuming scene frames."""
        self.stream = MetalStream(weights)
        reference, self.decoder = _stages(weights, threads)
        probe = np.random.default_rng(9).standard_normal(INPUT, dtype=np.float32)
        expected, = reference.run([FRONTIER], {"input.1": probe})
        result = self.stream.run(probe)
        if not np.allclose(expected, result, atol=5e-5, rtol=2e-5):
            raise ValueError("Metal prefix differs from CPU reference")
        self.timing = NanoTiming()
        self.tile_count = self.submissions = self.diff_ns = self.candidates = 0
        self.reset()

    def reset(self):
        """Always rewrite all maps after a cut. Retain the stream's timing history."""
        self._features = None
        self.last_mode = None
        self.last_pixels = 0

    def _run_timed(self, data, count, mode):
        """Charge upload, execution, synchronization and frontier copy to the selected path."""
        size = count if mode == "partial" else TILES
        start = perf_counter_ns()
        value = self.stream.run(data, size)
        self.timing.record(_bucket(count), mode, perf_counter_ns() - start)
        self.tile_count += size
        self.submissions += 1
        return value

    def encode(self, data):
        """Compare paired paths before trusting a cheaper batch. Never publish failed maps."""
        _check(data, INPUT)
        data = np.require(data, requirements=["C", "A"])
        count = TILES
        if self._features is not None:
            start = perf_counter_ns()
            count = self.stream.changed(data)
            self.diff_ns += perf_counter_ns() - start
            self.candidates += int(0 < count < TILES)
        if count == 0:
            self.last_mode, self.last_pixels = "repeat", 0
            return self._features.view()
        # The stream's previous maps become invalid as soon as a submission starts.
        self.reset()
        mode = self.timing.plan(_bucket(count))
        if mode == "probe":
            candidate = self._run_timed(data, count, "partial")
            value = self._run_timed(data, count, "full")
            if not np.array_equal(candidate, value):
                raise ValueError("Sparse Metal result differs from full Metal")
        else:
            value = self._run_timed(data, count, mode)
        self._features = value
        self.last_mode = mode
        self.last_pixels = (count if mode == "partial" else TILES) * TILE_SIDE**2
        if mode == "probe":
            self.last_pixels += count * TILE_SIDE**2
        return value.view()

    def stats(self):
        """Publish actual GPU work, including calibration and validation submissions."""
        return dict(self.timing.stats(), gpu_tiles=self.tile_count, gpu_submissions=self.submissions,
                    gpu_diff_ns=self.diff_ns, gpu_sparse_candidates=self.candidates)
