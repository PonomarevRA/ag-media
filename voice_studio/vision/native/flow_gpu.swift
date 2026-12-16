// Optional macOS shared library. One budget and queue serve all threads of the process.
import Foundation
import Metal

private let budget = 64 * 1024 * 1024

private final class Arena {
    let device: MTLDevice
    let queue: MTLCommandQueue
    private let lock = NSLock()
    private var buffers: [MTLBuffer] = []
    private var pipelines: [Int: MTLComputePipelineState] = [:]
    private var used = 0, active = 0, peak = 0, hits = 0, misses = 0

    /// A machine without a usable GPU must leave the CPU path available.
    init?() {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue() else { return nil }
        self.device = device
        self.queue = queue
    }

    /// Take exclusive ownership of an exact-size shared buffer, evicting only idle storage.
    func take(_ size: Int, reuse: Bool) -> MTLBuffer? {
        lock.lock()
        defer { lock.unlock() }
        guard size <= budget - active else { return nil }
        let buffer: MTLBuffer
        if reuse, let i = buffers.firstIndex(where: { $0.length == size }) {
            buffer = buffers.remove(at: i)
            hits += 1
        } else {
            while size > budget - used {
                guard !buffers.isEmpty else { return nil }
                used -= buffers.removeFirst().length
            }
            guard let fresh = device.makeBuffer(length: size, options: .storageModeShared) else { return nil }
            misses += 1
            buffer = fresh
            used += buffer.length
        }
        active += buffer.length
        peak = max(peak, active)
        return buffer
    }

    /// Return a completed allocation, optionally releasing it for the unpooled benchmark.
    func put(_ buffer: MTLBuffer, reuse: Bool) {
        lock.lock()
        defer { lock.unlock() }
        active -= buffer.length
        if reuse { buffers.append(buffer) }
        else { used -= buffer.length }
    }

    /// Expose live payloads and allocation counts separately from the GPU driver's memory.
    func counters() -> [Int64] {
        lock.lock()
        defer { lock.unlock() }
        return [used, active, peak, hits, misses, pipelines.count].map(Int64.init)
    }

    /// Fuse padding, LUT normalization and deinterleaving; specialize on output side.
    func pipeline(_ side: Int) -> MTLComputePipelineState? {
        lock.lock()
        defer { lock.unlock() }
        if let result = pipelines[side] { return result }
        let code = """
        #include <metal_stdlib>
        using namespace metal;
        kernel void preprocess(device const uchar *src [[buffer(0)]],
                               device float *dst [[buffer(1)]],
                               constant float *lut [[buffer(2)]],
                               constant uint4 &box [[buffer(3)]],
                               uint2 p [[thread_position_in_grid]]) {
            constexpr uint side = \(side);
            constexpr uint plane = side * side;
            if (p.x >= side || p.y >= side) { return; }
            uint x = p.x - box.x, y = p.y - box.y;
            uint index = p.y * side + p.x;
            bool inside = x < box.z && y < box.w;
            for (uint c = 0; c < 3; c++) {
                uint value = inside ? uint(src[(y * box.z + x) * 3 + c]) : 114u;
                dst[c * plane + index] = lut[3 * value + c];
            }
        }
        """
        guard let library = try? device.makeLibrary(source: code, options: nil),
              let function = library.makeFunction(name: "preprocess"),
              let result = try? device.makeComputePipelineState(function: function) else { return nil }
        if pipelines.count >= 8, let key = pipelines.keys.first { pipelines.removeValue(forKey: key) }
        pipelines[side] = result
        return result
    }

    /// One dispatch, with command completion before the readback or any lease return.
    func run(_ src: UnsafeRawPointer, _ dst: UnsafeMutableRawPointer, _ lut: UnsafeRawPointer,
             _ box: SIMD4<UInt32>, _ side: Int, reuse: Bool) -> Bool {
        let bytes = 3 * side * side
        let offset = (bytes + 255) & ~255
        guard let state = pipeline(side),
              let memory = take(offset + 4 * bytes, reuse: reuse) else { return false }
        defer { put(memory, reuse: reuse) }
        guard let command = queue.makeCommandBuffer(),
              let encoder = command.makeComputeCommandEncoder() else { return false }
        memory.contents().copyMemory(from: src, byteCount: Int(box.z * box.w * 3))
        encoder.setComputePipelineState(state)
        encoder.setBuffer(memory, offset: 0, index: 0)
        encoder.setBuffer(memory, offset: offset, index: 1)
        encoder.setBytes(lut, length: 3072, index: 2)
        var bounds = box
        encoder.setBytes(&bounds, length: 16, index: 3)
        let width = state.threadExecutionWidth
        let height = min(8, state.maxTotalThreadsPerThreadgroup / width)
        let groups = MTLSize(width: (side + width - 1) / width, height: (side + height - 1) / height, depth: 1)
        encoder.dispatchThreadgroups(groups, threadsPerThreadgroup: MTLSize(width: width, height: height, depth: 1))
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else { return false }
        dst.copyMemory(from: memory.contents().advanced(by: offset), byteCount: bytes * 4)
        return true
    }
}

private let arena = Arena()

/// The caller supplies contiguous HWC UInt8 pixels, 256 x 3 FP32 LUT and 3 x S x S FP32 output.
@_cdecl("ag_flow_prepare")
public func prepare(_ src: UnsafeRawPointer, _ dst: UnsafeMutableRawPointer, _ lut: UnsafeRawPointer,
                    _ width: Int, _ height: Int, _ left: Int, _ top: Int, _ side: Int, _ reuse: Int) -> Int32 {
    guard (1...2048).contains(side), (1...side).contains(width), (1...side).contains(height),
          (0...side-width).contains(left), (0...side-height).contains(top) else { return -1 }
    let box = SIMD4<UInt32>(UInt32(left), UInt32(top), UInt32(width), UInt32(height))
    return autoreleasepool {
        arena?.run(src, dst, lut, box, side, reuse: reuse != 0) == true ? 1 : 0
    }
}

/// Write six Int64 values into a caller-owned statistics buffer.
@_cdecl("ag_flow_stats")
public func stats(_ out: UnsafeMutablePointer<Int64>) -> Int32 {
    guard let values = arena?.counters() else { return 0 }
    for (i, v) in values.enumerated() { out[i] = v }
    return 1
}
