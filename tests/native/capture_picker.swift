import AppKit
import CoreMedia
import CoreVideo
import ScreenCaptureKit

/// Check routing, dimensions and late platform callbacks without sharing any content.
@main
struct CapturePickerCheck {
    /// Exercise each independent control combination, including the microphone-only shortcut.
    @MainActor static func main() async {
        guard #available(macOS 15, *) else { return }
        for audioOnly in [false, true] {
            for system in [false, true] {
                for choose in [false, true] {
                    let route = CaptureRoute(audioOnly: audioOnly, systemAudio: system, chooseSource: choose)
                    if audioOnly && !system { precondition(route == .microphone) }
                    else if choose { precondition(route == .picker) }
                    else { precondition(route == .currentDisplay) }
                }
            }
        }
        let retina = CaptureRoute.dimensions(points: CGSize(width: 615, height: 409), scale: 2)
        precondition(retina?.width == 1230 && retina?.height == 818)
        let portrait = CaptureRoute.dimensions(points: CGSize(width: 900, height: 1600), scale: 2)
        precondition(portrait?.width == 1080 && portrait?.height == 1920)
        let odd = CaptureRoute.dimensions(points: CGSize(width: 801, height: 601), scale: 1)
        precondition(odd?.width == 800 && odd?.height == 600)
        precondition(CaptureRoute.dimensions(points: .zero, scale: 2) == nil)
        precondition(CaptureRoute.dimensions(points: CGSize(width: 640, height: 480), scale: .nan) == nil)
        checkPanelPolicy()
        checkMaskedFrame()
        await checkCallbacks()
        print("Passed 8 capture routes, 5 canvas cases and picker cancellation/error handling")
    }

    /// Only a whole-display video may exclude the panel. Keep each other picker grant intact.
    @available(macOS 15, *)
    static func checkPanelPolicy() {
        for style in [SCShareableContentStyle.window, .application, .display] {
            for enabled in [false, true] {
                for video in [false, true] {
                    for access in [false, true] {
                        for count in 0...2 {
                            let policy = CapturePanelPolicy.forPicker(enabled: enabled, video: video, style: style,
                                                                      directAccess: access, displays: count)
                            if !enabled || !video || style != .display {
                                precondition(policy == .unchanged)
                            } else if access && count == 1 {
                                precondition(policy == .excludeWindow)
                            } else {
                                precondition(policy == .maskPanel)
                            }
                        }
                    }
                }
            }
        }
        print("Passed 72 whole-display exclusion combinations")
    }

    /// Verify top-left conversion on a secondary display, clipping, pixels and sample ownership.
    @available(macOS 15, *)
    static func checkMaskedFrame() {
        let display = CGRect(x: -200, y: 30, width: 200, height: 100)
        let mask = CapturePanelMask(panel: CGRect(x: -160, y: 90, width: 40, height: 20), display: display)
        precondition(mask.region(width: 400, height: 200) == CGRect(x: 60, y: 20, width: 120, height: 80))
        let clipped = CapturePanelMask(panel: CGRect(x: -20, y: 20, width: 40, height: 35), display: display)
        precondition(clipped.region(width: 200, height: 100) == CGRect(x: 170, y: 65, width: 30, height: 35))
        var image: CVPixelBuffer?
        CVPixelBufferCreate(nil, 200, 100, kCVPixelFormatType_32BGRA, nil, &image)
        let pixels = image!
        CVPixelBufferLockBaseAddress(pixels, [])
        memset(CVPixelBufferGetBaseAddress(pixels)!, 255, CVPixelBufferGetBytesPerRow(pixels) * 100)
        CVPixelBufferUnlockBaseAddress(pixels, [])
        var format: CMVideoFormatDescription?
        CMVideoFormatDescriptionCreateForImageBuffer(allocator: nil, imageBuffer: pixels, formatDescriptionOut: &format)
        var timing = CMSampleTimingInfo(duration: CMTime(value: 1, timescale: 15),
                                        presentationTimeStamp: CMTime(value: 6, timescale: 15), decodeTimeStamp: .invalid)
        var sample: CMSampleBuffer?
        CMSampleBufferCreateReadyWithImageBuffer(allocator: nil, imageBuffer: pixels, formatDescription: format!,
                                                sampleTiming: &timing, sampleBufferOut: &sample)
        let original = sample!
        let result = mask.redact(original)!
        precondition(result.presentationTimeStamp == original.presentationTimeStamp && result.duration == original.duration)
        for buffer in [pixels, result.imageBuffer!] {
            CVPixelBufferLockBaseAddress(buffer, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
            let bytes = CVPixelBufferGetBaseAddress(buffer)!
            for y in 0..<100 {
                for x in 0..<200 {
                    let offset = y * CVPixelBufferGetBytesPerRow(buffer) + x * 4
                    let hidden = buffer !== pixels && (30..<90).contains(x) && (10..<50).contains(y)
                    precondition(bytes.load(fromByteOffset: offset, as: UInt32.self) == (hidden ? 0xff000000 : 0xffffffff))
                }
            }
        }
        mask.invalidate()
        precondition(mask.redact(original) == nil)
        print("Passed picker redaction geometry, source integrity, pixels, timing and invalidation")
    }

    /// The observer must deliver exactly one outcome, and none after explicit cancellation.
    @available(macOS 15, *)
    @MainActor static func checkCallbacks() async {
        _ = NSApplication.shared
        let system = SCContentSharingPicker.shared
        let error = NSError(domain: "test", code: 9)
        var cancelled = 0
        var failed = 0
        let receive: (Result<SCContentFilter, Error>) -> Void = { result in
            guard case .failure(let cause) = result else { preconditionFailure("Unexpected capture") }
            if cause is CancellationError { cancelled += 1 }
            else { failed += 1 }
        }
        let first = CapturePicker(completion: receive)
        first.contentSharingPicker(system, didCancelFor: nil)
        first.contentSharingPickerStartDidFailWithError(error)
        let closed = CapturePicker(completion: receive)
        closed.contentSharingPickerStartDidFailWithError(error)
        closed.close()
        let next = CapturePicker(completion: receive)
        next.contentSharingPickerStartDidFailWithError(error)
        await Task { @MainActor in }.value
        precondition(cancelled == 1 && failed == 1)
    }
}
