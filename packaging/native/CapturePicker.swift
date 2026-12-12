import Foundation
import ScreenCaptureKit

/// Resolve the two independent audio controls before asking macOS to share anything.
@available(macOS 15, *)
enum CaptureRoute {
    case microphone, currentDisplay, picker

    init(audioOnly: Bool, systemAudio: Bool, chooseSource: Bool) {
        if audioOnly && !systemAudio { self = .microphone }
        else { self = chooseSource ? .picker : .currentDisplay }
    }

    /// Keep a fixed, even H.264 canvas for Retina, portrait and resized windows.
    static func dimensions(points: CGSize, scale: CGFloat) -> (width: Int, height: Int)? {
        guard points.width.isFinite, points.height.isFinite, scale.isFinite,
              points.width > 0, points.height > 0, scale > 0 else { return nil }
        let ratio = min(scale, 1920 / max(points.width, points.height))
        let width = max(2, Int(points.width * ratio) / 2 * 2)
        let height = max(2, Int(points.height * ratio) / 2 * 2)
        return (width, height)
    }
}

/// Protect only full-display video. Never turn a window or application grant into a display grant.
@available(macOS 15, *)
enum CapturePanelPolicy: Equatable {
    case unchanged, excludeWindow, maskPanel

    /// A one-time picker grant must retain its original filter when direct access is unavailable.
    static func forPicker(enabled: Bool, video: Bool, style: SCShareableContentStyle,
                          directAccess: Bool, displays: Int) -> Self {
        guard enabled, video, style == .display else { return .unchanged }
        return directAccess && displays == 1 ? .excludeWindow : .maskPanel
    }

    /// Build a window-specific exclusion, leaving all other Studio windows visible.
    static func excludingPanel(_ panelID: Int, on display: SCDisplay, windows: [SCWindow]) -> SCContentFilter? {
        guard panelID > 0, let id = CGWindowID(exactly: panelID),
              let panel = windows.first(where: { $0.windowID == id }) else { return nil }
        return SCContentFilter(display: display, excludingWindows: [panel])
    }
}

/// Each request owns a fresh observer so a late callback cannot start the next recording.
@available(macOS 15, *)
@MainActor
final class CapturePicker: NSObject, SCContentSharingPickerObserver {
    private var completion: ((Result<SCContentFilter, Error>) -> Void)?
    private var active = false

    init(completion: @escaping (Result<SCContentFilter, Error>) -> Void) {
        self.completion = completion
    }

    /// Limit consent to one user-selected source for the lifetime of this recording.
    func present(excluding panelID: Int) {
        let picker = SCContentSharingPicker.shared
        var configuration = SCContentSharingPickerConfiguration()
        configuration.allowedPickerModes = [.singleWindow, .singleApplication, .singleDisplay]
        configuration.excludedWindowIDs = [panelID]
        configuration.allowsChangingSelectedContent = false
        picker.defaultConfiguration = configuration
        picker.maximumStreamCount = 1
        picker.add(self)
        active = true
        picker.isActive = true
        picker.present()
    }

    /// Release system UI on cancellation, failure, normal stop or application shutdown.
    func close() {
        completion = nil
        guard active else { return }
        active = false
        let picker = SCContentSharingPicker.shared
        picker.remove(self)
        picker.isActive = false
    }

    /// Ignore subsequent notifications and changes concerning an already running stream.
    private func resolve(_ result: Result<SCContentFilter, Error>) {
        let reply = completion
        completion = nil
        reply?(result)
    }

    nonisolated func contentSharingPicker(_ picker: SCContentSharingPicker,
                                         didUpdateWith filter: SCContentFilter, for stream: SCStream?) {
        guard stream == nil else { return }
        Task { @MainActor in resolve(.success(filter)) }
    }

    nonisolated func contentSharingPicker(_ picker: SCContentSharingPicker, didCancelFor stream: SCStream?) {
        guard stream == nil else { return }
        Task { @MainActor in resolve(.failure(CancellationError())) }
    }

    nonisolated func contentSharingPickerStartDidFailWithError(_ error: Error) {
        Task { @MainActor in resolve(.failure(error)) }
    }
}
