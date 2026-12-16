// Metal backend for one ordered stream of the pinned NanoDet export.
// Calls on a stream are serialized by its owner. No buffers cross streams.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

enum Map { Image, Stem, Pooled, Left, Expanded, Right, Features, MapCount };
enum Kernel { Conv, MaxPool, Depth, Expand, Finish, KernelCount };
enum Filter { First, LeftDepth, LeftPoint, Expansion, RightDepth, RightPoint, FilterCount };
enum { InputCount = 3 * 416 * 416, OutputCount = 116 * 52 * 52, Grid = 13, InputSide = 416 / Grid, TileCount = Grid * Grid };

@interface NanoStream : NSObject {
@public
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipes[KernelCount];
    id<MTLBuffer> maps[MapCount], filters[FilterCount];
    BOOL ready;
}
@end
@implementation NanoStream
@end

// Convert OIHW and bias into padded groups of four output channels once.
// Only the last projection needs padding on the input side as well.
static BOOL loadFilters(NanoStream *s, id<MTLDevice> device, const float *weights, int count) {
    static const struct { int outputs, taps, stride; } layout[] = {
        {24,27,27}, {24,9,9}, {58,24,24}, {58,24,24}, {58,9,9}, {58,58,60}
    };
    for (int i = 0; i < FilterCount; i++) {
        int outputs = layout[i].outputs, taps = layout[i].taps, stride = layout[i].stride;
        int padded = (outputs + 3) & ~3;
        if (count < outputs * (taps + 1)) return NO;
        NSUInteger bytes = padded * (stride + 1) * sizeof(float);
        s->filters[i] = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!s->filters[i]) return NO;
        float *packed = s->filters[i].contents;
        memset(packed, 0, bytes);
        for (int c = 0; c < outputs; c++) {
            for (int k = 0; k < taps; k++) {
                packed[((c / 4) * stride + k) * 4 + c % 4] = weights[c * taps + k];
            }
            packed[padded * stride + c] = weights[outputs * taps + c];
        }
        weights += outputs * (taps + 1);
        count -= outputs * (taps + 1);
    }
    return count == 0;
}

// Keep intermediate feature planes GPU-private. Only input and final features
// require host access. The first dispatch initializes every pixel of every map.
static BOOL allocateMaps(NanoStream *s, id<MTLDevice> device) {
    static const NSUInteger sizes[] = {
        InputCount, 24*208*208, 24*104*104, 24*52*52, 60*104*104, 60*52*52, OutputCount
    };
    for (int i = 0; i < MapCount; i++) {
        MTLResourceOptions mode = i == Image || i == Features
            ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate;
        s->maps[i] = [device newBufferWithLength:sizes[i] * sizeof(float) options:mode];
        if (!s->maps[i]) return NO;
    }
    return YES;
}

// Compile at stream creation so a missing GPU or unsupported shader leaves
// the caller free to retain its existing detector.
// Mac2 is still needed for Intel Macs. The older compiler option keeps
// precise math on SDKs and OS versions predating MTLMathMode.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
void *nano_create(const char *metal_utf8, const float *weights, int count) {
    @autoreleasepool {
        if (!metal_utf8 || !weights || count != 7814) return NULL;
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (![device supportsFamily:MTLGPUFamilyApple4] && ![device supportsFamily:MTLGPUFamilyMac2])
            return NULL;
        NanoStream *s = [NanoStream new];
        s->queue = [device newCommandQueue];
        NSString *source = [NSString stringWithUTF8String:metal_utf8];
        if (!s->queue || !source) return NULL;
        MTLCompileOptions *options = [MTLCompileOptions new];
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if (@available(macOS 15, *)) options.mathMode = MTLMathModeSafe;
        else
#endif
            options.fastMathEnabled = NO;
        NSError *error = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:source options:options error:&error];
        if (!lib) {
            NSLog(@"NanoDet Metal compilation failed: %@", error.localizedDescription);
            return NULL;
        }
        NSString *names[] = {@"stem", @"pool", @"depthwise", @"expand_channels", @"finish_branch"};
        for (int i = 0; i < KernelCount; i++) {
            id<MTLFunction> fn = [lib newFunctionWithName:names[i]];
            if (!fn) return NULL;
            s->pipes[i] = [device newComputePipelineStateWithFunction:fn error:&error];
            if (!s->pipes[i]) return NULL;
        }
        if (!loadFilters(s, device, weights, count) || !allocateMaps(s, device)) return NULL;
        return (__bridge_retained void *)s;
    }
}

#pragma clang diagnostic pop

// Flatten selected tiles along X so small output tiles share one SIMD group.
// Y selects four channels.
// Each stage sees all tiles from its predecessor before reading across a seam.
static void dispatchStage(NanoStream *s, id<MTLComputeCommandEncoder> encoder, int count,
                          enum Kernel kernel, enum Map from, enum Map to, enum Filter filter,
                          NSUInteger side, NSUInteger groups) {
    id<MTLComputePipelineState> pipe = s->pipes[kernel];
    [encoder setComputePipelineState:pipe];
    [encoder setBuffer:s->maps[from] offset:0 atIndex:0];
    [encoder setBuffer:s->maps[to] offset:0 atIndex:1];
    if (filter != FilterCount) [encoder setBuffer:s->filters[filter] offset:0 atIndex:2];
    if (kernel == Finish) {
        uint32_t branch = from == Right;
        [encoder setBytes:&branch length:sizeof(branch) atIndex:4];
    }
    NSUInteger width = MIN(4 * pipe.threadExecutionWidth, pipe.maxTotalThreadsPerThreadgroup);
    [encoder dispatchThreads:MTLSizeMake(side * side * count, groups, 1)
       threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
}

// Submit the entire prefix in one command buffer. The host waits only for the
// CPU tail. A failed command invalidates every retained intermediate at once.
int nano_run(void *ctx, const float *input, const uint32_t *tiles, int count, float *output) {
    @autoreleasepool {
        if (!ctx || !input || !output || !tiles || count < 1 || count > TileCount) return 1;
        NanoStream *s = (__bridge NanoStream *)ctx;
        if (!s->ready && count != TileCount) return 2;
        bool seen[TileCount] = {false};
        for (int i = 0; i < count; i++) {
            if (tiles[i] >= TileCount || seen[tiles[i]]) return 3;
            seen[tiles[i]] = true;
        }
        s->ready = NO;
        memcpy(s->maps[Image].contents, input, InputCount * sizeof(float));
        id<MTLCommandBuffer> command = [s->queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [command computeCommandEncoder];
        if (!e) return 4;
        [e setBytes:tiles length:count * sizeof(uint32_t) atIndex:3];
        dispatchStage(s, e, count, Conv, Image, Stem, First, 16, 6);
        dispatchStage(s, e, count, MaxPool, Stem, Pooled, FilterCount, 8, 6);
        dispatchStage(s, e, count, Depth, Pooled, Left, LeftDepth, 4, 6);
        dispatchStage(s, e, count, Finish, Left, Features, LeftPoint, 4, 15);
        dispatchStage(s, e, count, Expand, Pooled, Expanded, Expansion, 8, 15);
        dispatchStage(s, e, count, Depth, Expanded, Right, RightDepth, 4, 15);
        dispatchStage(s, e, count, Finish, Right, Features, RightPoint, 4, 15);
        [e endEncoding];
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted) return 5;
        memcpy(output, s->maps[Features].contents, OutputCount * sizeof(float));
        s->ready = YES;
        return 0;
    }
}

// Drop the retained stream only after the last synchronous nano_run returns.
void nano_free(void *ctx) {
    if (ctx) CFRelease(ctx);
}

// Compare two host frames independently of Metal submission. Supply space
// for 169 tile ids. The stride-aligned halo includes changes across seams.
int nano_compare_169(const float *previous, const float *input, uint32_t *tiles) {
    if (!previous || !input || !tiles) return -1;
    int count = 0;
    for (uint32_t tile = 0; tile < TileCount; tile++) {
        int x = (tile % Grid) * InputSide, y = (tile / Grid) * InputSide;
        int left = x ? x - 8 : 0, top = y ? y - 8 : 0;
        size_t bytes = (x + InputSide - left) * sizeof(float);
        BOOL dirty = NO;
        for (int channel = 0; channel < 3 && !dirty; channel++) {
            for (int row = top; row < y + InputSide; row++) {
                int offset = (channel * 416 + row) * 416 + left;
                if (memcmp(previous + offset, input + offset, bytes) != 0) {
                    dirty = YES;
                    break;
                }
            }
        }
        if (dirty) tiles[count++] = tile;
    }
    return count;
}

// The input buffer still contains the last successful frame until nano_run.
int nano_changed_169(void *ctx, const float *input, uint32_t *tiles) {
    if (!ctx || !input || !tiles) return -1;
    NanoStream *s = (__bridge NanoStream *)ctx;
    if (!s->ready) return -2;
    return nano_compare_169(s->maps[Image].contents, input, tiles);
}
