import CoreVideo
import Foundation

/// Benchmark modes isolate cumulative changes. Capture uses the final mode.
enum ScreenOCRMode: Int {
    case full, unchanged, tiles, merged, tight, flatPanels

    var canSkip: Bool { self != .full }
    var usesTiles: Bool { rawValue >= Self.tiles.rawValue }
    var merges: Bool { rawValue >= Self.merged.rawValue }
    var tightens: Bool { rawValue >= Self.tight.rawValue }
}

/// Compare the last processed BGRA raster exactly, including chroma-only changes.
final class ScreenOCRChanges {
    private let tileWidth = 240
    private let tileHeight = 144
    private var bytes = Data()
    private var width = 0
    private var height = 0

    /// Reset after a failed read so the next frame can retry even if its pixels are unchanged.
    func invalidate() { width = 0 }

    /// Return a full frame at startup, or blocks with changed pixels since the previous sample.
    func regions(in frame: CVPixelBuffer, mode: ScreenOCRMode, refresh: Bool) -> [CGRect] {
        let columns = CVPixelBufferGetWidth(frame)
        let rows = CVPixelBufferGetHeight(frame)
        let full = CGRect(x: 0, y: 0, width: columns, height: rows)
        guard mode.canSkip else { return [full] }

        guard CVPixelBufferLockBaseAddress(frame, .readOnly) == kCVReturnSuccess else { return [full] }
        defer { CVPixelBufferUnlockBaseAddress(frame, .readOnly) }
        guard let source = CVPixelBufferGetBaseAddress(frame),
              CVPixelBufferGetPixelFormatType(frame) == kCVPixelFormatType_32BGRA else { return [full] }
        let stride = CVPixelBufferGetBytesPerRow(frame)
        let reset = width != columns || height != rows
        width = columns
        height = rows
        let packedStride = columns * 4
        if bytes.count != packedStride * rows { bytes = Data(count: packedStride * rows) }
        return bytes.withUnsafeMutableBytes { data in
            guard let previous = data.baseAddress else { return [full] }
            if reset {
                copyRows(from: source, stride: stride, to: previous)
                return [full]
            }
            if !mode.usesTiles {
                guard hasDifference(source, stride: stride, previous: previous) else { return [] }
                copyRows(from: source, stride: stride, to: previous)
                return [full]
            }
            let dirty = scan(source, stride: stride, previous: previous, tight: mode.tightens)
            guard !dirty.isEmpty else { return [] }
            return refresh ? [full] : dirty
        }
    }

    private func copyRows(from source: UnsafeRawPointer, stride: Int, to previous: UnsafeMutableRawPointer) {
        let row = width * 4
        if row == stride {
            memcpy(previous, source, row * height)
            return
        }
        for y in 0..<height { memcpy(previous + y * row, source + y * stride, row) }
    }

    private func hasDifference(_ source: UnsafeRawPointer, stride: Int, previous: UnsafeRawPointer) -> Bool {
        let row = width * 4
        if row == stride { return memcmp(previous, source, row * height) != 0 }
        for y in 0..<height where memcmp(previous + y * row, source + y * stride, row) != 0 { return true }
        return false
    }

    /// Compare tiles against packed scratch and write back only the changed rows.
    private func scan(_ source: UnsafeRawPointer, stride: Int, previous: UnsafeMutableRawPointer,
                      tight: Bool) -> [CGRect] {
        var dirty: [CGRect] = []
        for y in Swift.stride(from: 0, to: height, by: tileHeight) {
            let rows = min(tileHeight, height - y)
            for x in Swift.stride(from: 0, to: width, by: tileWidth) {
                let columns = min(tileWidth, width - x)
                let block = CGRect(x: x, y: y, width: columns, height: rows)
                if let changed = scanTile(block, source: source, stride: stride, previous: previous, tight: tight) {
                    dirty.append(changed)
                }
            }
        }
        return dirty
    }

    private func scanTile(_ box: CGRect, source: UnsafeRawPointer, stride: Int,
                          previous: UnsafeMutableRawPointer, tight: Bool) -> CGRect? {
        let x = Int(box.minX), y = Int(box.minY)
        let columns = Int(box.width), rows = Int(box.height)
        let length = columns * 4
        var left = columns, right = -1, top = rows, bottom = -1
        for offset in 0..<rows {
            let incoming = source + (y + offset) * stride + x * 4
            let saved = previous + ((y + offset) * width + x) * 4
            guard memcmp(incoming, saved, length) != 0 else { continue }
            if tight {
                // Binary search over prefixes and suffixes limits work even when most of the row changed.
                if left > 0 { left = min(left, matchingEdge(incoming, saved, columns: columns, fromEnd: false)) }
                if right < columns - 1 {
                    right = max(right, columns - 1 - matchingEdge(incoming, saved, columns: columns, fromEnd: true))
                }
            }
            top = min(top, offset)
            bottom = offset
            memcpy(saved, incoming, length)
        }
        guard bottom >= 0 else { return nil }
        if !tight { return box }
        return CGRect(x: x + left, y: y + top, width: right - left + 1, height: bottom - top + 1)
    }

    /// A matching prefix or suffix is monotonic in length, so each row takes logarithmic comparisons.
    private func matchingEdge(_ a: UnsafeRawPointer, _ b: UnsafeRawPointer,
                              columns: Int, fromEnd: Bool) -> Int {
        var low = 0, high = columns
        while high - low > 1 {
            let middle = (low + high) / 2
            let offset = fromEnd ? (columns - middle) * 4 : 0
            if memcmp(a + offset, b + offset, middle * 4) == 0 { low = middle }
            else { high = middle }
        }
        return low
    }

    /// Identify large solid fills or repeated stripe rows. Anything with varied glyph rows stays eligible.
    func isFlatPanel(_ region: CGRect, in frame: CVPixelBuffer) -> Bool {
        let columns = Int(region.width), rows = Int(region.height)
        guard columns >= 96, rows >= 48, CVPixelBufferGetPixelFormatType(frame) == kCVPixelFormatType_32BGRA,
              CVPixelBufferLockBaseAddress(frame, .readOnly) == kCVReturnSuccess else { return false }
        defer { CVPixelBufferUnlockBaseAddress(frame, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(frame) else { return false }
        let stride = CVPixelBufferGetBytesPerRow(frame)
        let start = UnsafeRawPointer(base) + Int(region.minY) * stride + Int(region.minX) * 4
        var uniformRow: UnsafeRawPointer?
        var stripeRow: UnsafeRawPointer?
        for y in 0..<rows {
            let row = start + y * stride
            if let stripeRow, memcmp(row, stripeRow, columns * 4) == 0 { continue }
            if let uniformRow, memcmp(row, uniformRow, columns * 4) == 0 { continue }
            let bands = longBands(row.assumingMemoryBound(to: UInt32.self), columns: columns)
            if bands.flat {
                uniformRow = row
            } else {
                // Require wide bands. Repeated narrow strokes can be text or a UI symbol.
                guard stripeRow == nil, bands.wide >= 3 else { return false }
                stripeRow = row
            }
        }
        return true
    }

    private func longBands(_ pixels: UnsafePointer<UInt32>, columns: Int) -> (flat: Bool, wide: Int) {
        var start = 0, wide = 0
        for x in 1..<columns where pixels[x] != pixels[start] {
            if x - start >= 12 { wide += 1 }
            start = x
        }
        if columns - start >= 12 { wide += 1 }
        return (start == 0, wide)
    }
}
