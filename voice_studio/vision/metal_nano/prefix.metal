// Pinned NanoDet graph through node 439. Each dispatch spans every selected
// tile. Maps keep their global coordinates so a stencil can read neighbouring
// tiles, including untouched pixels retained from the preceding frame.
#include <metal_stdlib>
using namespace metal;

// Translate the flattened index within a selected tile to a global map coordinate.
inline uint2 position(uint3 gid, constant uint *tiles, uint side) {
    uint area = side * side;
    uint tile = tiles[gid.x / area];
    uint localIndex = gid.x % area;
    return uint2(tile % 13, tile / 13) * side + uint2(localIndex % side, localIndex / side);
}

// Every LeakyRelu in this prefix carries the same slope in the audited graph.
inline float4 activate(float4 v) {
    return select(v * 0.1f, v, v >= 0.0f);
}

// The first convolution reads planar input and creates four channels per lane.
// Weights are packed as [output group, input channel, ky, kx, lane].
kernel void stem(device const float *image [[buffer(0)]], device float4 *out [[buffer(1)]],
                 constant float4 *w [[buffer(2)]], constant uint *tiles [[buffer(3)]],
                 uint3 gid [[thread_position_in_grid]]) {
    uint2 p = position(gid, tiles, 16);
    float4 sum = 0.0f;
    for (uint c = 0; c < 3; c++) {
        for (uint k = 0; k < 9; k++) {
            uint2 q = p * 2 + uint2(k % 3, k / 3) - 1;
            if (all(q < 416u)) {
                float v = image[(c * 416 + q.y) * 416 + q.x];
                sum = fma(float4(v), w[gid.y * 27 + c * 9 + k], sum);
            }
        }
    }
    out[(gid.y * 208 + p.y) * 208 + p.x] = activate(sum + w[6 * 27 + gid.y]);
}

// Pooling ignores out-of-bounds samples even when the entire field is negative.
kernel void pool(device const float4 *src [[buffer(0)]], device float4 *out [[buffer(1)]],
#ifdef NANO_MPS
                 // PyTorch supplies consecutive positional buffers.
                 constant uint *tiles [[buffer(2)]], uint3 gid [[thread_position_in_grid]]) {
#else
                 constant uint *tiles [[buffer(3)]], uint3 gid [[thread_position_in_grid]]) {
#endif
    uint2 p = position(gid, tiles, 8);
    float4 best = -INFINITY;
    for (uint k = 0; k < 9; k++) {
        uint2 q = p * 2 + uint2(k % 3, k / 3) - 1;
        if (all(q < 208u)) {
            best = max(best, src[(gid.y * 208 + q.y) * 208 + q.x]);
        }
    }
    out[(gid.y * 104 + p.y) * 104 + p.x] = best;
}

// Both branches have a depthwise 3x3 convolution with stride two and zero padding.
kernel void depthwise(device const float4 *src [[buffer(0)]], device float4 *out [[buffer(1)]],
                      constant float4 *w [[buffer(2)]], constant uint *tiles [[buffer(3)]],
                      uint3 gid [[thread_position_in_grid]], uint3 grid [[threads_per_grid]]) {
    uint2 p = position(gid, tiles, 4);
    float4 sum = 0.0f;
    for (uint k = 0; k < 9; k++) {
        uint2 q = p * 2 + uint2(k % 3, k / 3) - 1;
        if (all(q < 104u)) {
            sum = fma(src[(gid.y * 104 + q.y) * 104 + q.x], w[gid.y * 9 + k], sum);
        }
    }
    out[(gid.y * 52 + p.y) * 52 + p.x] = sum + w[grid.y * 9 + gid.y];
}

// Project four output channels. The last group in a 58-channel map is padded
// with two zero lanes to keep the same aligned loads in both branches.
template <uint groups, uint area>
inline float4 project(device const float4 *src, constant float4 *w, uint i, uint g) {
    float4 sum = 0.0f;
    for (uint j = 0; j < groups; j++) {
        float4 v = src[j * area + i];
        uint base = (g * groups + j) * 4;
        sum = fma(float4(v.x), w[base], sum);
        sum = fma(float4(v.y), w[base + 1], sum);
        sum = fma(float4(v.z), w[base + 2], sum);
        sum = fma(float4(v.w), w[base + 3], sum);
    }
    return activate(sum + w[15 * groups * 4 + g]);
}

// The right branch expands channels before spatial decimation.
kernel void expand_channels(device const float4 *src [[buffer(0)]], device float4 *out [[buffer(1)]],
                            constant float4 *w [[buffer(2)]], constant uint *tiles [[buffer(3)]],
                            uint3 gid [[thread_position_in_grid]]) {
    uint2 p = position(gid, tiles, 8);
    uint i = p.y * 104 + p.x;
    out[gid.y * 104 * 104 + i] = project<6, 104 * 104>(src, w, i, gid.y);
}

// Write directly into each half of the final NCHW map, fusing Concat.
kernel void finish_branch(device const float4 *src [[buffer(0)]], device float *out [[buffer(1)]],
                          constant float4 *w [[buffer(2)]], constant uint *tiles [[buffer(3)]],
                          uint3 gid [[thread_position_in_grid]], constant uint &branch [[buffer(4)]]) {
    uint2 p = position(gid, tiles, 4);
    uint i = p.y * 52 + p.x;
    float4 v = branch == 0 ? project<6, 52 * 52>(src, w, i, gid.y)
                           : project<15, 52 * 52>(src, w, i, gid.y);
    for (uint j = 0; j < 4; j++) {
        uint c = gid.y * 4 + j;
#ifdef NANO_MPS
        // Fuse the first channel shuffle into the MPS batch destination.
        if (c < 58) out[(2 * c + branch) * 52 * 52 + i] = v[j];
#else
        if (c < 58) out[(branch * 58 + c) * 52 * 52 + i] = v[j];
#endif
    }
}
