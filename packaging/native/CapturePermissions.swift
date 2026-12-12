import AppKit
import AVFoundation
import ScreenCaptureKit

/// Use the recorder's own authorization path. Listing sources never starts a stream.
@available(macOS 15, *)
enum DirectDisplayAccess {
    /// Call only after an explicit request for direct access or a direct recording.
    static func sources() async throws -> SCShareableContent {
        try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: false)
    }

    /// Keep a missing display or a system failure distinct from denied consent.
    static func denied(_ error: Error) -> Bool {
        let issue = error as NSError
        return issue.domain == SCStreamErrorDomain && issue.code == SCStreamError.Code.userDeclined.rawValue
    }
}

/// Permanent access for direct display capture is distinct from a single picker grant.
@available(macOS 15, *)
@MainActor
final class CapturePermissions: NSViewController {
    var usesPicker = false
    var choosePicker: (() -> Void)?

    enum Source: String, CaseIterable {
        case screen = "Экран", system = "Системный звук", microphone = "Микрофон"

        var settings: URL {
            let pane = self == .microphone ? "Privacy_Microphone" : "Privacy_ScreenCapture"
            return URL(string: "x-apple.systempreferences:com.apple.preference.security?" + pane)!
        }

        /// A failed screen preflight cannot distinguish first use from a previous denial.
        func status(screenAccess: Bool, microphone: AVAuthorizationStatus) -> Status {
            guard self == .microphone else { return screenAccess ? .allowed : .needed }
            switch microphone {
            case .authorized: return .allowed
            case .notDetermined: return .unrequested
            case .denied: return .denied
            case .restricted: return .restricted
            @unknown default: return .unknown
            }
        }
    }

    enum Status: String {
        case allowed = "Разрешено", needed = "Нужен доступ", unrequested = "Не запрошено"
        case denied = "Запрещено", restricted = "Ограничено", unknown = "Неизвестно"
        case onSelection = "При выборе"

        var symbol: (String, NSColor) {
            switch self {
            case .onSelection: return ("rectangle.on.rectangle", .systemBlue)
            case .allowed: return ("checkmark.circle.fill", .systemGreen)
            case .denied, .restricted: return ("xmark.circle.fill", .systemRed)
            default: return ("exclamationmark.circle.fill", .systemOrange)
            }
        }
    }

    private static let instructions = "«Выбор macOS» запрашивает доступ к выбранному источнику на одну запись. Разрешение микрофона выдаётся отдельно."
    private static let directInstructions = "Разрешение проверяется для запущенной сборки Studio. Если переключатель в macOS включён, для быстрого запуска используй «Выбор macOS»."
    private let hint = NSTextField(wrappingLabelWithString: CapturePermissions.instructions)
    private let usePicker = NSButton(title: "Выбор macOS", target: nil, action: nil)
    private let locate = NSButton(title: "Показать Studio в Finder", target: nil, action: nil)
    private(set) var screenTask: Task<Void, Never>?
    private var screenResult: Status?
    var preflight = { CGPreflightScreenCaptureAccess() }
    var microphoneStatus = { AVCaptureDevice.authorizationStatus(for: .audio) }
    var requestDisplay: () async throws -> Bool = {
        let content = try await DirectDisplayAccess.sources()
        return !content.displays.isEmpty
    }
    private var indicators: [Source: (NSImageView, NSTextField)] = [:]
    private let screenRequest = NSButton(title: "Запросить", target: nil, action: nil)
    private let micRequest = NSButton(title: "Запросить", target: nil, action: nil)
    private var requestingMic = false

    /// Lay out one accessible row per input, with direct links even after a denial.
    override func loadView() {
        let title = NSTextField(labelWithString: "Доступ к записи")
        title.font = .boldSystemFont(ofSize: 14)
        let refresh = NSButton(title: "Обновить", target: self, action: #selector(recheck))
        refresh.controlSize = .small
        let header = NSStackView(views: [title, NSView(), refresh])
        let grid = NSGridView()
        grid.rowAlignment = .firstBaseline
        grid.columnSpacing = 10
        grid.rowSpacing = 9
        for source in Source.allCases {
            let icon = NSImageView()
            icon.setAccessibilityElement(false)
            let label = NSTextField(labelWithString: "")
            indicators[source] = (icon, label)
            let indicator = NSStackView(views: [icon, label])
            indicator.spacing = 5
            indicator.alignment = .centerY
            let settings = NSButton(title: "Настройки…", target: self, action: #selector(openSettings(_:)))
            settings.identifier = NSUserInterfaceItemIdentifier(source.rawValue)
            settings.setAccessibilityLabel("Настройки macOS — " + source.rawValue)
            settings.controlSize = .small
            let request = source == .microphone ? micRequest : screenRequest
            if source != .system {
                request.controlSize = .small
                request.target = self
                request.action = #selector(requestAccess(_:))
                request.setAccessibilityLabel(source == .microphone
                    ? "Запросить доступ к микрофону" : "Запросить доступ к экрану и системному звуку")
            }
            grid.addRow(with: [NSTextField(labelWithString: source.rawValue), indicator,
                               source == .system ? NSGridCell.emptyContentView : request, settings])
        }
        grid.column(at: 1).width = 131
        grid.column(at: 2).width = screenRequest.fittingSize.width
        hint.font = .systemFont(ofSize: NSFont.smallSystemFontSize)
        hint.textColor = .secondaryLabelColor
        hint.preferredMaxLayoutWidth = 454
        hint.setContentCompressionResistancePriority(.required, for: .vertical)
        locate.isHidden = true
        locate.controlSize = .small
        locate.target = self
        locate.action = #selector(revealStudio)
        usePicker.isHidden = true
        usePicker.controlSize = .small
        usePicker.target = self
        usePicker.action = #selector(selectPicker)
        usePicker.toolTip = "Переключить источник записи на системный выбор экрана, окна или приложения"
        let stack = NSStackView(views: [header, grid, hint, locate, usePicker])
        stack.orientation = .vertical
        stack.alignment = .width
        stack.spacing = 12
        stack.edgeInsets = NSEdgeInsets(top: 15, left: 16, bottom: 15, right: 16)
        stack.setFrameSize(stack.fittingSize)
        view = stack
    }

    /// Probe only on demand and when returning from System Settings. Never start a stream.
    override func viewWillAppear() {
        super.viewWillAppear()
        recheck()
        NotificationCenter.default.addObserver(self, selector: #selector(recheck),
            name: NSApplication.didBecomeActiveNotification, object: NSApp)
    }

    /// Stop observing activation while the recording panel is in normal use.
    override func viewDidDisappear() {
        NotificationCenter.default.removeObserver(self, name: NSApplication.didBecomeActiveNotification, object: NSApp)
        super.viewDidDisappear()
    }

    /// Read persistent grants only. A picker selection belongs to its stream.
    @objc private func recheck() {
        let granted = preflight()
        if screenTask == nil && (granted || screenResult == .allowed) {
            screenResult = nil
            locate.isHidden = true
        }
        if screenTask == nil && screenResult == nil {
            hint.stringValue = usesPicker || granted ? Self.instructions : Self.directInstructions
        }
        display(screenAccess: granted, microphone: microphoneStatus())
    }

    /// Render a single consistent snapshot, also usable by tests without accessing any device.
    func display(screenAccess: Bool, microphone: AVAuthorizationStatus) {
        for source in Source.allCases {
            guard let (icon, label) = indicators[source] else { continue }
            let persistent = source.status(screenAccess: screenAccess, microphone: microphone)
            let status: Status
            if source == .microphone || screenAccess {
                status = persistent
            } else {
                status = usesPicker ? .onSelection : (screenResult ?? .needed)
            }
            let (symbol, tint) = status.symbol
            icon.image = NSImage(systemSymbolName: symbol, accessibilityDescription: nil)
            icon.contentTintColor = tint
            label.stringValue = status.rawValue
            label.setAccessibilityLabel(source.rawValue + " — " + status.rawValue)
        }
        screenRequest.isHidden = screenAccess || usesPicker
        usePicker.isHidden = screenAccess || usesPicker || choosePicker == nil
        micRequest.isHidden = microphone != .notDetermined
        micRequest.isEnabled = !requestingMic
        preferredContentSize = view.fittingSize
    }

    /// Only explicit requests may trigger a system consent dialog.
    @objc private func requestAccess(_ sender: NSButton) {
        if sender === screenRequest {
            requestScreen()
        } else if sender === micRequest && !requestingMic {
            requestingMic = true
            micRequest.isEnabled = false
            Task {
                _ = await AVCaptureDevice.requestAccess(for: .audio)
                requestingMic = false
                recheck()
            }
        }
    }

    /// Check actual display availability even when the passive Core Graphics check was negative.
    private func requestScreen() {
        guard !usesPicker, screenTask == nil else { return }
        screenRequest.isEnabled = false
        locate.isHidden = true
        hint.stringValue = "Запрашиваю доступ к экрану у macOS…"
        preferredContentSize = view.fittingSize
        screenTask = Task {
            defer {
                screenRequest.isEnabled = true
                screenTask = nil
            }
            do {
                let available = try await requestDisplay()
                screenResult = available ? .allowed : .unknown
                hint.stringValue = available
                    ? "Экран доступен для записи. Запись не начата."
                    : "macOS не вернула доступных дисплеев. Проверь подключение экрана и повтори запрос."
                display(screenAccess: available, microphone: microphoneStatus())
            } catch {
                if DirectDisplayAccess.denied(error) {
                    screenResult = .denied
                    hint.stringValue = "macOS не дала прямой доступ этой сборке Studio. Можно продолжить через «Выбор macOS». Для постоянного доступа заново добавь из Finder текущую Studio и перезапусти её."
                    locate.isHidden = false
                } else {
                    screenResult = .unknown
                    hint.stringValue = "Не удалось проверить экран. " + error.localizedDescription
                }
                display(screenAccess: false, microphone: microphoneStatus())
            }
        }
    }

    /// Let the user switch modes without requesting permission or starting a recording.
    @objc private func selectPicker() {
        choosePicker?()
    }

    /// Identify the running copy when an older installation is still listed in Settings.
    @objc private func revealStudio() {
        NSWorkspace.shared.activateFileViewerSelecting([Bundle.main.bundleURL])
    }

    /// Give a manual path if the OS cannot resolve its privacy deep link.
    @objc private func openSettings(_ sender: NSButton) {
        guard let id = sender.identifier, let source = Source(rawValue: id.rawValue) else { return }
        if !NSWorkspace.shared.open(source.settings) {
            let section = source == .microphone ? "Микрофон" : "Запись экрана и системного звука"
            hint.stringValue = "Открой Системные настройки → Конфиденциальность и безопасность → " + section
            preferredContentSize = view.fittingSize
        }
    }
}
