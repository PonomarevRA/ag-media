"""Run ordered NanoDet suppression on the same MPS queue as proposal generation."""
from functools import lru_cache

LANES = 32
KEEP = 20

# One SIMD group owns one image. Each lane handles every 32nd anchor in the
# atomic proposal buffer. Only the final selected rows cross to the host.
_SHADER = r"""
#include <metal_stdlib>
using namespace metal;

// Detect NaN and infinity without relying on compiler floating-point flags.
inline bool invalid(float x) {
    return (as_type<uint>(x) & 0x7f800000u) == 0x7f800000u;
}

// OpenCV shifts both axes by class * (max_coordinate + 1). Translate just
// one box by the relative shift to avoid precision loss at high class IDs.
inline float overlap(device const float *a, device const float *b, float gap) {
    float2 origin = float2(a[1], a[2]);
    float2 other = float2(b[1], b[2]) + (b[6] - a[6]) * gap;
    float2 hi = min(origin + float2(a[3], a[4]), other + float2(b[3], b[4]));
    float2 size = max(hi - max(origin, other), 0.f);
    float intersection = size.x * size.y;
    return intersection / (a[3] * a[4] + b[3] * b[4] - intersection);
}

// Select the highest surviving score in each round, then the first original
// anchor on a tie. This preserves greedy NMS even in chains of overlapping boxes.
kernel void suppress(device const float *input, device float *output,
                     uint image [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_threadgroup]],
                     uint width [[threads_per_simdgroup]]) {
    device float *out = output + image * (KEEP_ROWS + 1) * 7;
    device uint *header = reinterpret_cast<device uint *>(out);
    if (width != N_LANES) {
        if (lane == 0) header[1] = 1;
        return;
    }
    device const float *base = input + image * (CAP + 1) * 7;
    uint count = as_type<uint>(base[0]);
    if (as_type<uint>(base[1]) || count > CAP) {
        if (lane == 0) header[1] = 1;
        return;
    }
    float boundary = 0;
    bool unsafe = false;
    uint live = 0;
    for (uint j = lane; j < count; j += N_LANES) {
        device const float *row = base + (j + 1) * 7;
        for (uint k = 1; k <= 5; ++k) unsafe |= invalid(row[k]);
        unsafe |= row[3] < 1.e-2f || row[4] < 1.e-2f;
        boundary = max(boundary, max(row[1] + row[3], row[2] + row[4]));
        live |= 1u << (j / N_LANES);
    }
    if (simd_any(unsafe)) {
        if (lane == 0) header[1] = 1;
        return;
    }
    float gap = simd_max(boundary) + 1.f;
    uint kept = 0;
    while (kept < KEEP_ROWS && simd_any(live != 0)) {
        float high = -1;
        uint key = 0xffffffffu;
        for (uint bits = live; bits; bits &= bits - 1) {
            uint j = lane + ctz(bits) * N_LANES;
            device const float *row = base + (j + 1) * 7;
            uint order = uint(row[0]) * CAP + j;
            if (row[5] > high || (row[5] == high && order < key)) {
                high = row[5];
                key = order;
            }
        }
        float score = simd_max(high);
        uint winner = simd_min(high == score ? key : 0xffffffffu) % CAP;
        device const float *chosen = base + (winner + 1) * 7;
        if (lane < 7) out[(kept + 1) * 7 + lane] = chosen[lane];
        ++kept;
        for (uint bits = live; bits; bits &= bits - 1) {
            uint bit = ctz(bits);
            uint j = lane + bit * N_LANES;
            float iou = overlap(chosen, base + (j + 1) * 7, gap);
            // Re-evaluate uncertain comparisons with the original CPU graph.
            unsafe |= invalid(iou) || abs(iou - .45f) <= 1.e-4f;
            if (j == winner || iou > .45f) live &= ~(1u << bit);
        }
    }
    bool retry = simd_any(unsafe);
    if (lane == 0) {
        header[0] = kept;
        header[1] = uint(retry);
    }
}
"""


@lru_cache(maxsize=1)
def _shader(capacity):
    """Compile fixed bounds for the serving process, using one lane mask per thread."""
    import torch
    if not 1 <= capacity <= LANES * 32:
        raise ValueError("Proposal capacity exceeds Metal mask")
    source = _SHADER.replace("KEEP_ROWS", str(KEEP)).replace("CAP", str(capacity))
    return torch.mps.compile_shader(source.replace("N_LANES", str(LANES)))


def suppress(rows):
    """Queue NMS without reading counts on CPU. Each image keeps its own retry flag."""
    batch, slots, fields = rows.shape
    selected = rows.new_zeros((batch, KEEP + 1, fields))
    _shader(slots - 1).suppress(rows, selected, threads=batch * LANES, group_size=LANES)
    return selected
