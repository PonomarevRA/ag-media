import CoreVideo
import Foundation

/// Process one frame at a time with at most one newer frame retained from ScreenCaptureKit.
final class ScreenOCRStream: @unchecked Sendable {
    private struct Frame {
        let pixels: CVPixelBuffer
        let stamp: Int
    }

    private let queue = DispatchQueue(label: "ag-media-studio.screen-ocr", qos: .userInitiated)
    private let lock = NSLock()
    private let ocr: ScreenOCR
    private let deliver: @Sendable ([String], Int) -> Void
    private let onFailure: @Sendable () -> Void
    private var pending: Frame?
    private var working = false
    private var closed = false
    private var finished: CheckedContinuation<Void, Never>?
    private var failureReported = false

    init(language: String, deliver: @escaping @Sendable ([String], Int) -> Void,
         failure: @escaping @Sendable () -> Void) {
        ocr = ScreenOCR(language: language)
        self.deliver = deliver
        onFailure = failure
    }

    /// Coalesce busy input without blocking the screen recorder or losing the last submitted frame.
    func offer(_ pixels: CVPixelBuffer, at stamp: Int) {
        let launch = lock.withLock {
            guard !closed else { return false }
            pending = Frame(pixels: pixels, stamp: stamp)
            if working { return false }
            working = true
            return true
        }
        if launch { queue.async { [self] in drain() } }
    }

    /// Wait for the active and final pending frame when stopping the recorder.
    func finish() async {
        await withCheckedContinuation { continuation in
            let wait = lock.withLock {
                closed = true
                guard working else { return false }
                finished = continuation
                return true
            }
            if !wait { continuation.resume() }
        }
    }

    private func drain() {
        guard let frame = takeFrame() else { return }
        let started = DispatchTime.now()
        do {
            let result = try ocr.process(frame.pixels, at: frame.stamp)
            failureReported = false
            if !result.updates.isEmpty { deliver(result.updates, frame.stamp) }
        } catch {
            if !failureReported { onFailure() }
            failureReported = true
        }
        // Cap continuous activity at five reads per second, without delaying an isolated change.
        queue.asyncAfter(deadline: started + .milliseconds(200)) { [self] in drain() }
    }

    private func takeFrame() -> Frame? {
        let value = lock.withLock { () -> (Frame?, CheckedContinuation<Void, Never>?) in
            if let frame = pending {
                pending = nil
                return (frame, nil)
            }
            working = false
            let waiter = finished
            finished = nil
            return (nil, waiter)
        }
        value.1?.resume()
        return value.0
    }
}
