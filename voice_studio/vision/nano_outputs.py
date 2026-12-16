"""Bounded readback of NanoDet proposals with optional per-image Metal NMS."""
from functools import lru_cache
from math import isfinite
import os

import numpy as np

ANCHORS = 3549
CAPACITY = 256
FIELDS = 7

# The first row stores the number of selected anchors and a retry flag. Threads reserve
# rows independently. The host restores original anchor order before NMS can break ties.
_SHADER = r"""
#include <metal_stdlib>
using namespace metal;

inline float distance_bins(device const float *logits) {
    float peak = logits[0];
    for (uint i = 1; i < 8; ++i) peak = max(peak, logits[i]);
    float sum = 0, mean = 0;
    for (uint i = 0; i < 8; ++i) {
        float p = precise::exp(logits[i] - peak);
        sum += p;
        mean += p * float(i);
    }
    return mean / sum;
}

kernel void proposals(device const float *packed, device const float *limits,
                      device float *result, uint tid [[thread_position_in_grid]]) {
    uint image = tid / 3549, anchor = tid % 3549;
    device const float *p = packed + tid * 112;
    device float *base = result + image * (MAX_PROPOSALS + 1) * 7;
    device atomic_uint *header = reinterpret_cast<device atomic_uint *>(base);
    float best = p[0];
    uint cls = 0;
    bool bad = false;
    for (uint c = 0; c < 112; ++c) {
        // Bit checks work also under relaxed floating point compilation.
        bad |= (as_type<uint>(p[c]) & 0x7f800000u) == 0x7f800000u;
        if (c < 80 && p[c] > best) {
            best = p[c];
            cls = c;
        }
    }
    float limit = limits[image];
    if (bad || abs(best - limit) <= 3e-6f) {
        atomic_store_explicit(header + 1, 1u, memory_order_relaxed);
        return;
    }
    if (!cls || best < limit) return;
    uint slot = atomic_fetch_add_explicit(header, 1u, memory_order_relaxed);
    if (slot >= MAX_PROPOSALS) return;
    uint level = anchor < 2704 ? 0 : (anchor < 3380 ? 1 : 2);
    uint local_id = anchor - (level == 0 ? 0 : (level == 1 ? 2704 : 3380));
    uint side = 52 >> level, stride = 8 << level;
    float2 center = float2(local_id % side, local_id / side) * float(stride) + float(stride - 1) * .5f;
    float4 d;
    for (uint j = 0; j < 4; ++j) d[j] = distance_bins(p + 80 + 8*j) * float(stride);
    device float *row = base + (1 + slot) * 7;
    row[0] = float(anchor);
    row[1] = center.x - d.x;
    row[2] = center.y - d.y;
    row[3] = d.x + d.z;
    row[4] = d.y + d.w;
    row[5] = best;
    row[6] = float(cls);
}
"""


@lru_cache(maxsize=1)
def _metal():
    """Compile the single-dispatch path once for all batches in the serving process."""
    import torch
    return torch.mps.compile_shader(_SHADER.replace("MAX_PROPOSALS", str(CAPACITY)))


def _unpack(rows, *, selected=False):
    """Reject a whole image on overflow or invalid output, preserving other batch members."""
    result = []
    for image in rows:
        count, retry = image[0, :2].view(np.uint32)
        if retry or count > min(CAPACITY, len(image) - 1):
            result.append(([], [], [], True))
            continue
        data = image[1:1+int(count)]
        if not np.isfinite(data).all():
            result.append(([], [], [], True))
            continue
        if not selected:
            data = data[data[:, 0].argsort()]
        row = data[:, 1:5].tolist(), data[:, 5].tolist(), data[:, 6].astype(int).tolist(), False
        # Preserve the original four fields for unfiltered candidates and retries.
        result.append((*row, True) if selected else row)
    return result


class GPUOutputs:
    """Fuse class selection, confidence filtering and distributional box regression."""

    def __init__(self):
        """The first true GPU input determines which implementation is used."""
        self.backend = None
        self.nms = os.getenv("AG_MEDIA_GPU_NMS") == "1"

    def decode(self, packed, thresholds):
        """Return boxes, scores, classes and retry, appending True only after GPU NMS."""
        import torch
        if (not isinstance(packed, torch.Tensor) or packed.device.type not in ("cuda", "mps")
                or packed.ndim != 3 or packed.shape[1:] != (ANCHORS, 112)
                or not 1 <= len(packed) <= 8 or packed.dtype != torch.float32):
            raise ValueError("Expected GPU float32 [1..8, 3549, 112] NanoDet outputs")
        if len(thresholds) != len(packed) or any(not isfinite(t) or not 0 <= t <= 1 for t in thresholds):
            raise ValueError("One finite score threshold in [0,1] is required for each image")
        with torch.inference_mode():
            limits = torch.tensor(thresholds, device=packed.device, dtype=torch.float32)
            if packed.device.type == "mps" and hasattr(torch.mps, "compile_shader"):
                result = torch.zeros((len(packed), CAPACITY+1, FIELDS), device=packed.device, dtype=torch.float32)
                _metal().proposals(packed.contiguous(), limits, result, threads=len(packed)*ANCHORS)
                self.backend = "metal"
                if self.nms:
                    try:
                        from voice_studio.vision.nano_nms import suppress
                        selected = suppress(result).cpu().numpy()
                    except (ImportError, RuntimeError, TypeError, AttributeError):
                        # A provider without compatible SIMD kernels keeps OpenCV NMS.
                        self.nms = False
                    else:
                        self.backend = "metal-nms"
                        return _unpack(selected, selected=True)
            else:
                result = self._torch_rows(packed, limits)
                self.backend = packed.device.type + "-torch"
            return _unpack(result.cpu().numpy())

    @staticmethod
    def _torch_rows(packed, limits):
        """Use portable Torch operations with fixed-size top-k to avoid host count queries."""
        import torch
        n = len(packed)
        scores, classes = packed[:, :, :80].max(dim=2)
        valid = (classes != 0) & (scores >= limits[:, None])
        near = (scores - limits[:, None]).abs() <= 3e-6
        retry = near.any(dim=1) | ~torch.isfinite(packed).flatten(1).all(dim=1)
        # Earlier anchors rank higher; padding is ignored beyond the recorded count.
        rank = torch.arange(ANCHORS, 0, -1, device=packed.device, dtype=torch.float32)
        ids = (rank * valid).topk(CAPACITY, dim=1).indices
        logits = packed[:, :, 80:].gather(1, ids[:, :, None].expand(-1, -1, 32))
        bins = torch.arange(8, device=packed.device, dtype=torch.float32)
        offsets = (logits.reshape(n, CAPACITY, 4, 8).softmax(dim=3) * bins).sum(dim=3)
        index = ids.float()
        level = (index >= 2704).float() + (index >= 3380).float()
        local = index - (index >= 2704)*2704 - (index >= 3380)*676
        stride = torch.where(level == 0, 8., torch.where(level == 1, 16., 32.))
        side = 416. / stride
        x = (local % side) * stride + (stride - 1.) * .5
        y = (local / side).floor() * stride + (stride - 1.) * .5
        left, top, right, bottom = (offsets * stride[:, :, None]).unbind(2)
        data = torch.stack((index, x-left, y-top, left+right, top+bottom,
                            scores.gather(1, ids), classes.gather(1, ids).float()), dim=2)
        header = torch.zeros((n, 1, FIELDS), device=packed.device, dtype=torch.int32)
        header[:, 0, 0] = valid.sum(1, dtype=torch.int32)
        header[:, 0, 1] = retry.int()
        return torch.cat((header.view(torch.float32), data), dim=1)
