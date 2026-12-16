"""Offline reuse of NanoDet's first 12 ONNX operations for exact local edits.

One instance serves one ordered stream. The caller owns preprocessing and must
not mutate the input until encode returns. No request history is shared globally.
"""
from hashlib import sha256
from pathlib import Path

import numpy as np

from voice_studio.vision.portable_nano import HEADS, MODEL_SHA

INPUT = (1, 3, 416, 416)
FEATURES = (1, 116, 52, 52)
FRONTIER = "439"
CUT = 12
STRIDE = 8
TILE = 13
MAX_TILES = 5


def cpu_session(model, threads=1):
    """Use a paired CPU policy; more aggressive layout fusion can change rounding at a cut."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    return ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])


def _stages(weights, threads):
    """Split only the audited local export before the first fixed-spatial reshape."""
    import onnx
    from voice_studio.graph_runtime.partition import fragment

    content = Path(weights).read_bytes()
    if sha256(content).hexdigest() != MODEL_SHA:
        raise ValueError("Expected the qualified NanoDet export")
    model = onnx.load_from_string(content)
    graph = model.graph
    spec = onnx.helper.make_tensor_value_info
    fp32 = onnx.TensorProto.FLOAT
    image = spec("input.1", fp32, [1, 3, "height", "width"])
    tile = spec(FRONTIER, fp32, [1, 116, "rows", "columns"])
    full = spec(FRONTIER, fp32, list(FEATURES))
    front = fragment(model, graph.node[:CUT], [image], [tile], "nanodet-encoder")
    back = fragment(model, graph.node[CUT:], [full], graph.output, "nanodet-heads")
    return cpu_session(front, threads), cpu_session(back, threads)


def regions():
    """Yield output slices, aligned input slices with halo, and valid local output slices.

    Three padded 3x3 operations with stride 2 have radius 1+2+4 = 7.
    Output i sees pixels 8i-7 through 8i+7. Starting the crop at 8i-8
    preserves the stride origin; discard the first output at interior edges.
    The last output already ends exactly on the last input pixel of the tile.
    """
    for y in range(0, FEATURES[2], TILE):
        for x in range(0, FEATURES[3], TILE):
            top, left = max(0, y - 1), max(0, x - 1)
            output = np.s_[:, :, y:y + TILE, x:x + TILE]
            source = np.s_[:, :, top * STRIDE:(y + TILE) * STRIDE, left * STRIDE:(x + TILE) * STRIDE]
            valid = np.s_[:, :, y - top:, x - left:]
            yield output, source, valid


REGIONS = tuple(regions())


def _check(data, shape):
    """Reject malformed or nonfinite tensors before storing or publishing features."""
    if not isinstance(data, np.ndarray) or data.shape != shape or data.dtype != np.float32:
        raise ValueError(f"Expected a float32 tensor with shape {shape}")
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite tensor")


class NanoFeatures:
    """Emit immutable stride-8 features for several consumers, then optionally run all heads."""

    def __init__(self, weights, *, threads=1):
        """Load the split model and check tiled arithmetic on this execution provider."""
        if type(threads) is not int or not 1 <= threads <= 64:
            raise ValueError("Expected 1 to 64 CPU threads")
        self.encoder, self.decoder = _stages(weights, threads)
        self.partial_enabled = self._qualify()
        self.reset()

    def reset(self):
        """Forget the prior clip; a disabled tile path stays disabled for this session."""
        self._input = self._features = None
        self.last_mode = None
        self.last_pixels = 0

    def _run(self, data):
        """Run the same prefix on a whole image or a stride-aligned crop."""
        result, = self.encoder.run([FRONTIER], {"input.1": np.ascontiguousarray(data)})
        return result

    def _patch(self, data, previous, selected):
        """Write only valid centers to a new array, leaving earlier consumers' maps intact."""
        result = previous.copy()
        pixels = 0
        for output, source, valid in selected:
            tile = data[source]
            local = self._run(tile)[valid]
            _check(local, (1, FEATURES[1], TILE, TILE))
            result[output] = local
            pixels += tile.shape[2] * tile.shape[3]
        return result, pixels

    def _qualify(self):
        """Reject a runtime that changes convolution rounding or shape on any tile geometry."""
        probe = np.random.default_rng(8).standard_normal(INPUT, dtype=np.float32)
        reference = self._run(probe)
        _check(reference, FEATURES)
        try:
            tiled, _ = self._patch(probe, np.empty_like(reference), REGIONS)
            return np.array_equal(tiled, reference)
        except Exception:
            # ORT providers use several unrelated native exception types.
            return False

    def _window(self, data, changed):
        """The fixed-tile baseline falls back to a full pass for large edits."""
        return None

    def _update(self, data):
        """Use exact input bytes, including halo, never optical similarity or a hash alone."""
        if self._input is not None:
            changed = data.view(np.uint32) != self._input.view(np.uint32)
            if not changed.any():
                return self._features, "repeat", 0
            if self.partial_enabled:
                selected = [tile for tile in REGIONS if changed[tile[1]].any()]
                if 0 < len(selected) <= MAX_TILES:
                    try:
                        result, pixels = self._patch(data, self._features, selected)
                        return result, "partial", pixels
                    except Exception:
                        # Discard incomplete output. Retry the whole front, never just the tail.
                        self.partial_enabled = False
                else:
                    try:
                        window = self._window(data, changed)
                        if window is not None:
                            return window
                    except Exception:
                        self.partial_enabled = False
        return self._run(data), "full", INPUT[2] * INPUT[3]

    def encode(self, data):
        """Accept normalized [1,3,416,416] FP32 and return stable [1,116,52,52] FP32."""
        _check(data, INPUT)
        result, mode, pixels = self._update(data)
        if mode != "repeat":
            _check(result, FEATURES)
            result.setflags(write=False)
            # Studio reuses its input scratch. Keep only one private full-sized snapshot.
            self._input = data.copy()
            self._features = result
        self.last_mode, self.last_pixels = mode, pixels
        return result.view()

    def heads(self, features):
        """Return the six NanoDet outputs in Studio order from a shared full feature map."""
        _check(features, FEATURES)
        outputs = self.decoder.run(list(HEADS), {FRONTIER: features})
        for i, output in enumerate(outputs):
            _check(output, (1, (52 >> (i // 2)) ** 2, 32 if i % 2 else 80))
        return outputs


def window_bounds(changed):
    """Enclose every affected output cell in one rectangle, rounded to four-cell blocks."""
    limits = []
    for axis in (2, 3):
        reduce_axes = (0, 1, 5 - axis)
        positions = np.flatnonzero(changed.any(axis=reduce_axes))
        if not len(positions):
            return None
        # A changed pixel p affects centers k*8 with |p - k*8| <= 7.
        first = int(positions[0]) // STRIDE
        end = (int(positions[-1]) + STRIDE - 1) // STRIDE + 1
        limits.extend((first // 4 * 4, min(FEATURES[axis], (end + 3) // 4 * 4)))
    return tuple(limits)


class WindowFeatures(NanoFeatures):
    """Handle broad edits with stable margins, including letterboxed portrait or landscape video."""

    def __init__(self, weights, *, threads=1):
        """Remember only tested crop geometries, never image data, across shot boundaries."""
        super().__init__(weights, threads=threads)
        self.windows = {}

    def _window(self, data, changed):
        """Prefer one contiguous dispatch over scattered tiles when a wide border is unchanged."""
        bounds = window_bounds(changed)
        if not bounds:
            return None
        y, bottom, x, right = bounds
        top, left = max(0, y - 1), max(0, x - 1)
        area = (bottom - top) * (right - left) * STRIDE**2
        if area * 5 > INPUT[2] * INPUT[3] * 4:
            return None
        if not self.windows.get(bounds, True) or (bounds not in self.windows and len(self.windows) >= 32):
            return None
        crop = data[:, :, top * STRIDE:bottom * STRIDE, left * STRIDE:right * STRIDE]
        local = self._run(crop)[:, :, y-top:, x-left:]
        _check(local, (1, FEATURES[1], bottom - y, right - x))
        result = self._features.copy()
        result[:, :, y:bottom, x:right] = local
        if bounds not in self.windows:
            full = self._run(data)
            self.windows[bounds] = np.array_equal(result, full)
            return full, "window_probe", area + INPUT[2] * INPUT[3]
        return result, "window", area
