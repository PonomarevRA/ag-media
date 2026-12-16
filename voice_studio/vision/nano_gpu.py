"""Whole-graph FP32 NanoDet provider for the pinned 416 px ShuffleNet export.

The graph runs all pyramid levels and both prediction branches as one frame
batch. Only the input and the final packed predictions cross the CPU boundary.
"""
from hashlib import sha256
import os
from pathlib import Path

import numpy as np

from voice_studio.vision.portable_nano import HEADS, MODEL_SHA

MAX_BATCH = 8
CELLS = (2704, 676, 169)
SIZES = (4, 8, 4)


def _weights(path):
    """Use fixed topology only with the exact export that supplied its convolutions."""
    data = Path(path).read_bytes()
    if sha256(data).hexdigest() != MODEL_SHA:
        raise ValueError("Unknown NanoDet export")
    import onnx
    graph = onnx.load_from_string(data).graph
    tensors = {v.name: v for v in graph.initializer}
    layers = []
    for node in graph.node:
        if node.op_type != "Conv":
            continue
        params = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        kernel = onnx.numpy_helper.to_array(tensors[node.input[1]])
        bias = onnx.numpy_helper.to_array(tensors[node.input[2]])
        layers.append((kernel, bias, params["strides"][0], params["pads"][0], params["group"]))
    if len(layers) != 73:
        raise ValueError("Unexpected NanoDet backbone")
    return layers


def _check(batch):
    """Reject non-native or malformed frame batches before allocating GPU tensors."""
    if (not isinstance(batch, np.ndarray) or batch.dtype != np.float32 or batch.ndim != 4
            or batch.shape[1:] != (3, 416, 416) or not 1 <= batch.shape[0] <= MAX_BATCH
            or not batch.flags.c_contiguous or not np.isfinite(batch).all()):
        raise ValueError("Expected finite contiguous float32 [1..8, 3, 416, 416]")


def _unpack(outputs):
    """Return CPU views in the interleaved OpenCV order in portable_nano.HEADS."""
    if outputs.shape[1:] != (sum(CELLS), 112) or outputs.dtype != np.float32 or not np.isfinite(outputs).all():
        raise ValueError("Invalid NanoDet prediction")
    heads = []
    start = 0
    for size in CELLS:
        level = outputs[:, start:start + size]
        heads.extend((level[:, :, :80], level[:, :, 80:]))
        start += size
    return heads


class _TorchBody:
    """Bind model parameters once on a real Metal/CUDA device, without CPU fallback."""

    def __init__(self, layers, device):
        """Load the optional provider only when chosen for this local detector."""
        if device not in ("mps", "cuda"):
            raise ValueError("Unsupported GPU backend")
        if device == "mps" and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
            raise RuntimeError("Disable PyTorch MPS CPU fallback before importing torch")
        import torch
        if device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("Metal is unavailable")
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        self.torch = torch
        self.device = device
        self.layers = []
        for weights, bias, stride, padding, groups in layers:
            kernel = torch.tensor(weights, device=device).contiguous(memory_format=torch.channels_last)
            self.layers.append((kernel, torch.tensor(bias, device=device), stride, padding, 1, groups))

    def _conv(self, x, index, activate=False):
        """Apply one bias-fused convolution with optional backbone activation."""
        ops = self.torch.nn.functional
        value = ops.conv2d(x, *self.layers[index])
        return ops.leaky_relu(value, negative_slope=0.1) if activate else value

    def _stage(self, x, index, blocks, first=0):
        """Downsample once, then update one half of the shuffled channels per block."""
        conv = self._conv
        for step in range(first, blocks):
            if step == 0:
                left = conv(conv(x, index), index + 1, True)
                right = x
                index += 2
            else:
                left, right = x.chunk(2, dim=1)
            right = conv(right, index, True)
            right = conv(conv(right, index + 1), index + 2, True)
            index += 3
            # The export concatenates these halves then reshapes and transposes them.
            x = self.torch.stack((left, right), dim=2).flatten(1, 2)
        return x, index

    def _pyramid(self, x, frontier, shuffled):
        """Preserve the bidirectional additive pyramid and half-pixel resize rule."""
        resize = self.torch.nn.functional.interpolate
        levels = []
        if frontier:
            # ONNX output 439 concatenates the two branches before the first shuffle.
            if not shuffled:
                left, right = x.chunk(2, dim=1)
                x = self.torch.stack((left, right), dim=2).flatten(1, 2)
            x, index = self._stage(x, 6, SIZES[0], first=1)
        else:
            x, index = self._stage(x, 1, SIZES[0])
        levels.append(x)
        for blocks in SIZES[1:]:
            x, index = self._stage(x, index, blocks)
            levels.append(x)
        fine, mid, coarse = [self._conv(level, index + i) for i, level in enumerate(levels)]
        mid = mid + resize(coarse, size=26, mode="bilinear", align_corners=False)
        fine = fine + resize(mid, size=52, mode="bilinear", align_corners=False)
        mid = mid + resize(fine, size=26, mode="bilinear", align_corners=False)
        coarse = coarse + resize(mid, size=13, mode="bilinear", align_corners=False)
        return fine, mid, coarse

    def forward(self, batch, *, frontier=False, shuffled=False):
        """Keep all six heads on device, optionally resuming at the v9 feature frontier."""
        torch = self.torch
        with torch.inference_mode():
            # The Metal prefix writes this already shuffled tensor on our MPS stream.
            x = batch if shuffled else torch.from_numpy(batch).to(self.device, memory_format=torch.channels_last)
            if not frontier:
                x = torch.nn.functional.max_pool2d(self._conv(x, 0, True), 3, 2, 1)
            packed = []
            for level, y in enumerate(self._pyramid(x, frontier, shuffled)):
                base = 58 + level * 5
                for i in range(base, base + 4):
                    y = self._conv(y, i, True)
                logits = self._conv(y, base + 4).flatten(2).transpose(1, 2)
                packed.append(torch.cat((logits[:, :, :80].sigmoid(), logits[:, :, 80:]), dim=2))
            return torch.cat(packed, dim=1)


class NanoGPU:
    """Resident batched detector with explicit GPU selection and numerical qualification."""

    def __init__(self, weights, *, backend=None):
        """Check a nonuniform input against the original independent ONNX graph before use."""
        import sys
        backend = backend or ("mps" if sys.platform == "darwin" else "cuda")
        if backend not in ("mps", "cuda"):
            raise ValueError("Unsupported GPU backend")
        self.backend = backend
        self._body = _TorchBody(_weights(weights), backend)
        self.validation = self._qualify(weights)

    def _qualify(self, weights):
        """One CPU reference during setup; inference never invokes a CPU layer."""
        from voice_studio.vision.portable_nano import create_session, run
        reference = create_session(weights, "CPUExecutionProvider")
        probe = np.random.default_rng(4242).uniform(-1, 1, (1, 3, 416, 416)).astype(np.float32)
        expected = run(reference, probe)
        actual = self.heads(probe)
        errors = []
        for name, output, target in zip(HEADS, actual, expected, strict=True):
            error = float(np.max(np.abs(output - target)))
            errors.append(error)
            if not np.allclose(output, target, atol=1e-4, rtol=1e-4):
                raise ValueError(f"GPU head {name} failed parity: max absolute error {error}")
        return {"max_abs": max(errors), "head_max_abs": errors, "model_sha256": MODEL_SHA,
                "reference": "CPUExecutionProvider", "fp32": True, "convolutions": 73}

    def packed(self, batch):
        """Return GPU FP32 [N,3549,112] probabilities and raw box logits in scale order."""
        _check(batch)
        return self._body.forward(batch)

    def packed_from_features(self, features):
        """Run the remaining 67 convolutions from host NCHW maps supplied by v9."""
        if (not isinstance(features, np.ndarray) or features.dtype != np.float32
                or features.ndim != 4 or features.shape[1:] != (116, 52, 52)
                or not 1 <= features.shape[0] <= MAX_BATCH or not features.flags.c_contiguous
                or not features.flags.writeable or not np.isfinite(features).all()):
            raise ValueError("Invalid NanoDet frontier 439")
        return self._body.forward(features, frontier=True)

    def packed_from_device(self, features):
        """Consume the qualified post-shuffle MPS batch without a host read or layout conversion."""
        torch = self._body.torch
        if (self.backend != "mps" or not isinstance(features, torch.Tensor)
                or features.device.type != "mps" or features.dtype != torch.float32
                or features.ndim != 4 or features.shape[1:] != (116, 52, 52)
                or not 1 <= len(features) <= MAX_BATCH or not features.is_contiguous()):
            raise ValueError("Invalid NanoDet device frontier")
        return self._body.forward(features, frontier=True, shuffled=True)

    def heads(self, batch):
        """Materialize the complete graph's six host predictions in a single transfer."""
        return _unpack(self.packed(batch).cpu().numpy())
