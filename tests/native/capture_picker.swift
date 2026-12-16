import AppKit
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
        checkPanelVisibility()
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
                                precondition(policy == .hidePanel)
                            }
                        }
                    }
                }
            }
        }
        print("Passed 72 whole-display exclusion combinations")
    }

    /// Use a tiny nonactivating panel to check real AppKit ordering without recording the desktop.
    @available(macOS 15, *)
    @MainActor static func checkPanelVisibility() {
        _ = NSApplication.shared
        let panel = NSPanel(contentRect: NSRect(x: 40, y: 40, width: 32, height: 24),
                            styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
        panel.isReleasedWhenClosed = false
        panel.hidesOnDeactivate = false
        panel.animationBehavior = .none
        defer { panel.close() }

        let visibility = CapturePanelVisibility()
        panel.orderFront(nil)
        let frame = panel.frame
        precondition(panel.isVisible && !visibility.hidden)
        visibility.hide(panel)
        precondition(!panel.isVisible && visibility.hidden)
        visibility.hide(panel)
        precondition(!panel.isVisible && visibility.hidden)
        visibility.restore(panel, shuttingDown: false)
        precondition(panel.isVisible && !visibility.hidden && panel.frame == frame)

        // A late cleanup must respect a window the user has since dismissed.
        panel.orderOut(nil)
        visibility.restore(panel, shuttingDown: false)
        precondition(!panel.isVisible && !visibility.hidden)

        panel.orderFront(nil)
        visibility.hide(panel)
        precondition(!panel.isVisible && visibility.hidden)
        visibility.restore(panel, shuttingDown: true)
        precondition(!panel.isVisible && !visibility.hidden && panel.frame == frame)
        visibility.restore(panel, shuttingDown: false)
        precondition(!panel.isVisible && !visibility.hidden)
        print("Passed panel hiding, frame preservation, single restoration and shutdown")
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
