import CoreMedia
import CoreVideo
import Foundation
import os

/// A one-time display grant cannot be widened to a new filter. Redact a fixed area
/// in a private buffer before delivery to the movie writer, preview or OCR.
final class CapturePanelMask {
    let panel: CGRect
    private let display: CGRect
    private let invalid = OSAllocatedUnfairLock(initialState: false)
    // Only the recorder's serial sample queue touches the pool.
    private var pool: CVPixelBufferPool?
    private var format: CMVideoFormatDescription?

    init(panel: CGRect, display: CGRect) {
        self.panel = panel
        self.display = display
    }

    /// Reject subsequent frames after a display reconfiguration.
    func invalidate() {
        invalid.withLock { $0 = true }
    }

    /// AppKit is bottom-up in global points, video is top-down in display-local pixels.
    func region(width: Int, height: Int) -> CGRect {
        let bounds = panel.insetBy(dx: -10, dy: -10).intersection(display)
        guard !bounds.isNull else { return .null }
        let sx = CGFloat(width) / display.width
        let sy = CGFloat(height) / display.height
        let pixels = CGRect(x: (bounds.minX - display.minX) * sx, y: (display.maxY - bounds.maxY) * sy,
                            width: bounds.width * sx, height: bounds.height * sy)
        return pixels.integral.intersection(CGRect(x: 0, y: 0, width: width, height: height))
    }

    /// Preserve timestamps and avoid mutating the system-owned IOSurface.
    func redact(_ sample: CMSampleBuffer) -> CMSampleBuffer? {
        guard !invalid.withLock({ $0 }), let source = sample.imageBuffer,
              CVPixelBufferGetPixelFormatType(source) == kCVPixelFormatType_32BGRA else { return nil }
        let width = CVPixelBufferGetWidth(source)
        let height = CVPixelBufferGetHeight(source)
        let rect = region(width: width, height: height)
        if rect.isNull { return sample }
        guard let output = buffer(width: width, height: height),
              CVPixelBufferLockBaseAddress(source, .readOnly) == kCVReturnSuccess else { return nil }
        defer { CVPixelBufferUnlockBaseAddress(source, .readOnly) }
        guard CVPixelBufferLockBaseAddress(output, []) == kCVReturnSuccess else { return nil }
        let copied = copyRows(source, into: output, covering: rect)
        CVPixelBufferUnlockBaseAddress(output, [])
        guard copied else { return nil }
        if format == nil {
            CMVideoFormatDescriptionCreateForImageBuffer(allocator: nil, imageBuffer: output,
                                                         formatDescriptionOut: &format)
        }
        guard let format, !invalid.withLock({ $0 }) else { return nil }
        var timing = CMSampleTimingInfo(duration: sample.duration, presentationTimeStamp: sample.presentationTimeStamp,
                                        decodeTimeStamp: sample.decodeTimeStamp)
        var result: CMSampleBuffer?
        CMSampleBufferCreateReadyWithImageBuffer(allocator: nil, imageBuffer: output, formatDescription: format,
                                                sampleTiming: &timing, sampleBufferOut: &result)
        return result
    }

    /// Reuse BGRA surfaces at the encoder's fixed resolution.
    private func buffer(width: Int, height: Int) -> CVPixelBuffer? {
        if pool == nil {
            let attributes: [CFString: Any] = [kCVPixelBufferWidthKey: width, kCVPixelBufferHeightKey: height,
                kCVPixelBufferPixelFormatTypeKey: kCVPixelFormatType_32BGRA, kCVPixelBufferIOSurfacePropertiesKey: [:]]
            CVPixelBufferPoolCreate(nil, nil, attributes as CFDictionary, &pool)
        }
        guard let pool else { return nil }
        var output: CVPixelBuffer?
        CVPixelBufferPoolCreatePixelBuffer(nil, pool, &output)
        guard let output, CVPixelBufferGetWidth(output) == width, CVPixelBufferGetHeight(output) == height else { return nil }
        return output
    }

    /// Copy only visible pixels on masked rows. Respect each buffer's alignment.
    private func copyRows(_ input: CVPixelBuffer, into output: CVPixelBuffer, covering rect: CGRect) -> Bool {
        guard let src = CVPixelBufferGetBaseAddress(input),
              let dst = CVPixelBufferGetBaseAddress(output) else { return false }
        let rowBytes = CVPixelBufferGetWidth(input) * 4
        let srcStride = CVPixelBufferGetBytesPerRow(input)
        let dstStride = CVPixelBufferGetBytesPerRow(output)
        let left = Int(rect.minX) * 4
        let right = Int(rect.maxX) * 4
        let rows = Int(rect.minY)..<Int(rect.maxY)
        var black: UInt32 = 0xff000000
        for y in 0..<CVPixelBufferGetHeight(input) {
            let from = src.advanced(by: y * srcStride)
            let to = dst.advanced(by: y * dstStride)
            if rows.contains(y) {
                memcpy(to, from, left)
                memset_pattern4(to.advanced(by: left), &black, right - left)
                memcpy(to.advanced(by: right), from.advanced(by: right), rowBytes - right)
            } else {
                memcpy(to, from, rowBytes)
            }
        }
        return true
    }
}
