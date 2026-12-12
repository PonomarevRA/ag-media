import AppKit
import AVFoundation
import ScreenCaptureKit

/// Exercise the real control layout with synthetic statuses, without opening settings or TCC.
@main
struct CapturePermissionsCheck {
    /// Validate every screen/microphone combination on a single panel across refreshes.
    @MainActor
    static func main() async {
        guard #available(macOS 15, *) else { return }
        _ = NSApplication.shared
        let controller = CapturePermissions()
        let view = controller.view
        let grid = view.subviews.compactMap { $0 as? NSGridView }.first!
        let cases: [(AVAuthorizationStatus, String)] = [
            (.authorized, "Разрешено"), (.notDetermined, "Не запрошено"),
            (.restricted, "Ограничено"), (.denied, "Запрещено")
        ]
        for screen in [false, true] {
            for (mic, expected) in cases {
                controller.display(screenAccess: screen, microphone: mic)
                view.setFrameSize(controller.preferredContentSize)
                view.layoutSubtreeIfNeeded()
                precondition(view.frame.width > 350 && view.frame.width < 540 && view.frame.height > 120)
                for (index, source) in CapturePermissions.Source.allCases.enumerated() {
                    let indicator = grid.cell(atColumnIndex: 1, rowIndex: index).contentView as! NSStackView
                    let label = indicator.arrangedSubviews[1] as! NSTextField
                    let required = index == 2 ? expected : (screen ? "Разрешено" : "Нужен доступ")
                    precondition(label.stringValue == required && label.frame.width >= label.intrinsicContentSize.width - 1)
                    precondition((indicator.arrangedSubviews[0] as! NSImageView).image != nil)
                    let button = grid.cell(atColumnIndex: 3, rowIndex: index).contentView as! NSButton
                    precondition(button.identifier?.rawValue == source.rawValue && button.action != nil)
                    precondition(source.settings.query == (index == 2 ? "Privacy_Microphone" : "Privacy_ScreenCapture"))
                }
                precondition(grid.cell(atColumnIndex: 2, rowIndex: 0).contentView?.isHidden == screen)
                precondition(grid.cell(atColumnIndex: 2, rowIndex: 2).contentView?.isHidden == (mic != .notDetermined))
            }
        }
        controller.usesPicker = true
        controller.display(screenAccess: false, microphone: .denied)
        for index in 0...2 {
            let row = grid.cell(atColumnIndex: 1, rowIndex: index).contentView as! NSStackView
            let label = row.arrangedSubviews[1] as! NSTextField
            precondition(label.stringValue == (index == 2 ? "Запрещено" : "При выборе"))
        }
        precondition(grid.cell(atColumnIndex: 2, rowIndex: 0).contentView?.isHidden == true)
        await checkRequests()
        print("Passed 9 permission snapshots and screen request actions")
    }

    /// Drive the real buttons with controlled replies. No OS privacy prompts or recording.
    @available(macOS 15, *)
    @MainActor
    static func checkRequests() async {
        let controller = CapturePermissions()
        controller.preflight = { false }
        controller.microphoneStatus = { .authorized }
        let stack = controller.view as! NSStackView
        let header = stack.arrangedSubviews[0] as! NSStackView
        let refresh = header.arrangedSubviews.last as! NSButton
        let grid = stack.arrangedSubviews[1] as! NSGridView
        let hint = stack.arrangedSubviews[2] as! NSTextField
        let locate = stack.arrangedSubviews[3] as! NSButton
        let usePicker = stack.arrangedSubviews[4] as! NSButton
        var switches = 0
        controller.choosePicker = { switches += 1 }
        let request = grid.cell(atColumnIndex: 2, rowIndex: 0).contentView as! NSButton
        let rows = (0...2).map { index in
            let row = grid.cell(atColumnIndex: 1, rowIndex: index).contentView as! NSStackView
            return row.arrangedSubviews[1] as! NSTextField
        }
        var calls = 0
        controller.requestDisplay = {
            calls += 1
            throw NSError(domain: SCStreamErrorDomain, code: SCStreamError.Code.userDeclined.rawValue)
        }
        refresh.performClick(nil)
        precondition(calls == 0 && !request.isHidden && !usePicker.isHidden)
        usePicker.performClick(nil)
        precondition(switches == 1 && calls == 0)
        request.performClick(nil)
        precondition(!request.isEnabled && hint.stringValue.contains("Запрашиваю"))
        request.performClick(nil)
        await controller.screenTask?.value
        precondition(calls == 1 && request.isEnabled && !locate.isHidden)
        precondition(rows.map(\.stringValue) == ["Запрещено", "Запрещено", "Разрешено"])
        precondition(hint.stringValue.contains("Finder") && locate.action != nil)
        stack.setFrameSize(controller.preferredContentSize)
        stack.layoutSubtreeIfNeeded()
        precondition(stack.frame.width < 540 && hint.frame.height >= 30 && locate.frame.height > 0)

        controller.requestDisplay = { throw NSError(domain: "test", code: -3801) }
        request.performClick(nil)
        await controller.screenTask?.value
        precondition(rows[0].stringValue == "Неизвестно" && locate.isHidden)
        precondition(hint.stringValue.contains("Не удалось проверить"))
        controller.requestDisplay = { false }
        request.performClick(nil)
        await controller.screenTask?.value
        precondition(hint.stringValue.contains("дисплеев") && !request.isHidden)
        controller.requestDisplay = { true }
        request.performClick(nil)
        await controller.screenTask?.value
        precondition(rows.allSatisfy { $0.stringValue == "Разрешено" } && request.isHidden)
        refresh.performClick(nil)
        precondition(!request.isHidden && !hint.stringValue.contains("Экран доступен"))
        controller.preflight = { true }
        refresh.performClick(nil)
        precondition(request.isHidden && usePicker.isHidden && rows[0].stringValue == "Разрешено")
    }
}
