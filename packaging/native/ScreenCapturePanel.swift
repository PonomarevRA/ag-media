import AppKit
import AVKit
import ScreenCaptureKit

/// User-owned recording panel with live preview and a seekable joint timeline.
@available(macOS 15, *)
@MainActor
final class ScreenCapturePanel: NSWindowController, NSWindowDelegate, NSTableViewDataSource, NSTableViewDelegate {
    var openMixer: (() -> Void)?
    private enum Phase { case idle, selecting, starting, recording, stopping, analyzing }
    private let root: URL
    private let client: ScreenCaptureClient
    private let screen = NSImageView()
    private let player = AVPlayerView()
    private let status = NSTextField(wrappingLabelWithString: "Выбери источники звука и начни запись.")
    private let clock = NSTextField(labelWithString: "00:00")
    private let system = NSButton(checkboxWithTitle: "Системный звук", target: nil, action: nil)
    private let mic = NSButton(checkboxWithTitle: "Микрофон", target: nil, action: nil)
    private let liveText = NSButton(checkboxWithTitle: "OCR экрана", target: nil, action: nil)
    private let audioOnly = NSButton(checkboxWithTitle: "Только звук", target: nil, action: nil)
    private let captureMode = NSPopUpButton()
    private let excludePanel = NSButton(checkboxWithTitle: "Без панели", target: nil, action: nil)
    private var captionHiddenViews: [NSView] = []
    private var compactHeight: CGFloat = 242
    private var stopMenuCommand: NSMenuItem?
    private var captionMode = false
    private var panelMask: CapturePanelMask?
    private var savedMaxSize: NSSize?
    private var picker: CapturePicker?
    private let systemLevel = ScreenCapturePanel.meter()
    private let micLevel = ScreenCapturePanel.meter()
    private let language = NSPopUpButton()
    private let captions = CaptureCaptions()
    private let storage = NSButton(title: "Записи", target: nil, action: nil)
    private let listen = NSButton()
    private var playbackTask: Task<Void, Never>?
    private var checkingSpace = false
    private var lastSpaceCheck: TimeInterval = 0
    private let model = NSPopUpButton()
    private let cleanup = NSPopUpButton()
    private let speechOnly = NSButton()
    private let compact = NSButton()
    private var expandedViews: [NSView] = []
    private var expandedSize = NSSize.zero
    private var settingsWidth: NSLayoutConstraint?
    private var fullTimeline: [CaptureCue] = []
    private let preferences = UserDefaults.standard
    private let modelIDs = ["auto", "whisper-live", "whisper-base", "whisper-small", "whisper-recovery", "gigaam-v4"]
    private var selectedModel: String { modelIDs[model.indexOfSelectedItem] }
    private let table = NSTableView()
    private let record = NSButton(title: "Записать", target: nil, action: nil)
    private let permissions = NSButton(title: "Разрешения", target: nil, action: nil)
    private let permissionPopover = NSPopover()
    private let open = NSButton(title: "Открыть…", target: nil, action: nil)
    private let folder = NSButton(title: "Показать файлы", target: nil, action: nil)
    private let analyze = NSButton(title: "Анализировать вместе", target: nil, action: nil)
    private let retry = NSButton(title: "Дочитать звук", target: nil, action: nil)
    private let previewContainer = NSView()
    private var previewMinimum: NSLayoutConstraint?
    private var previewHeight: NSLayoutConstraint?
    private var phase: Phase = .idle
    private var session: CaptureSession?
    private var recorder: ScreenCaptureRecorder?
    private var rows: [CaptureCue] = []
    private var pending: [CaptureChunk] = []
    private var failed = Set<String>()
    private var recordingNote: String?
    private var speakerWarning: String?
    private var isolationWarning: String?
    private var lastSystemStart: Int?
    private let fallbackNote = "Модель недоступна · применена сильная очистка"
    private var speakerFloor: [CaptureSource: Int] = [:]
    private var handlingAudio = false
    private var shuttingDown = false
    private var startup: Task<Void, Never>?
    private var stopping: Task<Void, Never>?
    private var clockTimer: Timer?
    private var clockOrigin: TimeInterval?
    private var lastSound: [CaptureSource: TimeInterval] = [:]
    private var lastScreenSave = -5000
    private var screenOCRUnavailable = false
    private var screenOCRWarming = false
    private var screenOCRPrepared = false

    init(origin: URL, data: URL, token: String) {
        root = data.appendingPathComponent("screen-recordings", isDirectory: true)
        client = ScreenCaptureClient(origin: origin, token: token)
        let panel = NSPanel(contentRect: NSRect(x: 0, y: 0, width: 534, height: 594),
                            styleMask: [.titled, .closable, .resizable, .utilityWindow], backing: .buffered, defer: false)
        super.init(window: panel)
        panel.title = "Запись экрана"
        panel.minSize = NSSize(width: 485, height: 450)
        panel.isFloatingPanel = true
        panel.hidesOnDeactivate = false
        panel.isReleasedWhenClosed = false
        panel.delegate = self
        assemble(panel)
        if preferences.bool(forKey: "captureCompact") {
            compact.state = .on
            toggleCompact()
        }
        updateControls()
        panel.center()
    }

    required init?(coder: NSCoder) { nil }

    /// Honor both menu entries when reopening the same floating panel.
    func selectAudioOnly(_ enabled: Bool) {
        guard phase == .idle, !handlingAudio else { return }
        audioOnly.state = enabled ? .on : .off
        changeCaptureMode()
    }

    /// Give the local recognizer time to load while the user is choosing capture options.
    func prepareOCR() {
        guard audioOnly.state == .off, liveText.state == .on, !screenOCRPrepared, !screenOCRWarming else { return }
        screenOCRWarming = true
        updateControls()
        Task { [weak self] in
            let ready = await Task.detached(priority: .utility) { (try? ScreenOCR.warmup()) != nil }.value
            guard let self else { return }
            self.screenOCRWarming = false
            self.screenOCRPrepared = ready
            self.updateControls()
        }
    }

    /// Assemble standard AppKit controls in compact rows without embedding a browser.
    private func assemble(_ panel: NSPanel) {
        let content = NSView()
        panel.contentView = content
        let preview = previewContainer
        preview.wantsLayer = true
        preview.layer?.backgroundColor = NSColor.black.cgColor
        screen.imageScaling = .scaleProportionallyUpOrDown
        screen.setAccessibilityLabel("Предпросмотр экрана")
        player.controlsStyle = .inline
        player.setAccessibilityLabel("Запись экрана")
        for view in [screen, player] {
            view.translatesAutoresizingMaskIntoConstraints = false
            preview.addSubview(view)
            NSLayoutConstraint.activate([
                view.topAnchor.constraint(equalTo: preview.topAnchor),
                view.leadingAnchor.constraint(equalTo: preview.leadingAnchor),
                view.trailingAnchor.constraint(equalTo: preview.trailingAnchor),
                view.bottomAnchor.constraint(equalTo: preview.bottomAnchor)
            ])
        }
        player.isHidden = true
        let height = preview.heightAnchor.constraint(equalToConstant: 215)
        // Let the preview shrink before the settings or transcript lose their minimum height.
        height.priority = NSLayoutConstraint.Priority(499)
        let minimum = preview.heightAnchor.constraint(greaterThanOrEqualToConstant: 120)
        NSLayoutConstraint.activate([height, minimum])
        previewHeight = height
        previewMinimum = minimum

        system.state = .on
        mic.state = .on
        liveText.state = .on
        excludePanel.state = .on
        excludePanel.toolTip = "Исключить панель и субтитры из записи всего экрана и OCR. При разовом доступе область панели в видео закрывается маской, а само окно остаётся на экране."
        excludePanel.setAccessibilityLabel("Исключить панель из записи экрана и OCR")
        liveText.toolTip = "Распознавать текст, когда меняется содержимое экрана"
        audioOnly.target = self
        audioOnly.action = #selector(changeCaptureMode)
        audioOnly.toolTip = "Записывать и расшифровывать звук с разделением голосов"
        clock.font = .monospacedDigitSystemFont(ofSize: 12, weight: .semibold)
        systemLevel.setAccessibilityLabel("Уровень системного звука")
        micLevel.setAccessibilityLabel("Уровень микрофона")
        language.addItems(withTitles: ["Авто", "Русский", "English"])
        language.setAccessibilityLabel("Язык речи")
        captureMode.addItems(withTitles: ["Выбор macOS", "Текущий экран"])
        captureMode.setAccessibilityLabel("Источник захвата")
        captureMode.toolTip = "Выбери окно, приложение или экран перед записью. Виртуальный микшер не нужен."
        model.addItems(withTitles: ["Авто · Studio", "Whisper Live Q5", "Whisper Base", "Whisper Small",
                                    "Whisper Turbo", "GigaAM v4 · RU"])
        model.setAccessibilityLabel("Модель распознавания речи")
        model.toolTip = "Модель для новых фрагментов и повтора. GigaAM v4 требует установленный русский мод."
        cleanup.addItems(withTitles: ["Выкл.", "Мягко", "Средне", "Сильно", "Изоляция голоса"])
        cleanup.setAccessibilityLabel("Очистка звука для распознавания")
        cleanup.toolTip = "Для субтитров, говорящих и прослушивания. «Изоляция голоса» подавляет эхо динамиков и выделяет речь при наличии музыки. Если модель недоступна, применяется сильная очистка. Оригинал сохраняется."
        for (box, key) in [(system, "captureSystem"), (mic, "captureMic"), (liveText, "captureOCR"), (excludePanel, "captureExcludePanel")] {
            if let value = preferences.object(forKey: key) as? Bool { box.state = value ? .on : .off }
        }
        for (menu, key) in [(captureMode, "captureMode"), (cleanup, "captureCleanup")] {
            let index = preferences.integer(forKey: key)
            menu.selectItem(at: menu.itemArray.indices.contains(index) ? index : 0)
        }
        model.selectItem(at: modelIDs.firstIndex(of: preferences.string(forKey: "captureModel") ?? "") ?? 0)
        for control in [captureMode, system, mic, model, language, cleanup, liveText, excludePanel] as [NSControl] {
            control.target = self
            control.action = #selector(sourceChanged)
        }
        syncLanguage()
        let settings = captureSettings()

        for (button, action) in [(record, #selector(toggleRecording)), (open, #selector(openRecording)),
                                 (folder, #selector(revealFiles)), (retry, #selector(retrySpeech)),
                                 (analyze, #selector(analyzeRecording))] {
            button.target = self
            button.action = action
            button.bezelStyle = .rounded
        }
        for action in [open, folder, retry, analyze] {
            action.controlSize = .small
        }
        let files = horizontal([open, folder, NSView(), retry, analyze])
        clock.setAccessibilityLabel("Время записи")
        for (button, action) in [(speechOnly, #selector(toggleSpeech)), (compact, #selector(toggleCompact))] {
            button.title = ""
            button.isBordered = false
            button.imagePosition = .imageOnly
            button.target = self
            button.action = action
            button.widthAnchor.constraint(equalToConstant: 26).isActive = true
            button.heightAnchor.constraint(equalToConstant: 24).isActive = true
        }
        compact.setButtonType(.toggle)
        speechOnly.setButtonType(.toggle)
        speechOnly.state = preferences.bool(forKey: "captureSpeechOnly") ? .on : .off
        updateIcons()
        let transport = horizontal([record, clock, NSView(), speechOnly, compact])
        let separator = NSBox()
        separator.boxType = .separator
        status.alignment = .left
        status.font = .systemFont(ofSize: NSFont.smallSystemFontSize)
        status.textColor = .secondaryLabelColor
        status.maximumNumberOfLines = 3
        status.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        permissions.image = NSImage(systemSymbolName: "lock.shield", accessibilityDescription: nil)
        permissions.imagePosition = .imageLeading
        permissions.setAccessibilityLabel("Проверить разрешения")
        permissions.target = self
        permissions.action = #selector(checkPermissions)
        permissions.toolTip = "Проверить доступ к экрану, системному звуку и микрофону без записи"
        storage.target = self
        storage.action = #selector(openStorage)
        storage.controlSize = .small
        storage.isBordered = false
        storage.image = NSImage(systemSymbolName: "folder", accessibilityDescription: "Все записи")
        storage.imagePosition = .imageLeading
        storage.toolTip = "Размер всех записей · Открыть папку в Finder для очистки"
        storage.setAccessibilityLabel("Размер всех записей и папка в Finder")
        listen.setButtonType(.toggle)
        listen.isBordered = false
        listen.title = ""
        listen.target = self
        listen.action = #selector(switchPlayback)
        listen.imagePosition = .imageOnly
        listen.widthAnchor.constraint(equalToConstant: 26).isActive = true
        let feedback = horizontal([status, NSView(), listen, storage])
        feedback.distribution = .fill
        status.setContentHuggingPriority(.defaultHigh, for: .horizontal)
        captionHiddenViews = [transport, feedback]
        captions.configure(panel)
        captions.expand.target = self
        captions.expand.action = #selector(expandCaptions)
        captions.stop.target = self
        captions.stop.action = #selector(toggleRecording)
        refreshSpace()

        let list = timelineTable()
        list.heightAnchor.constraint(greaterThanOrEqualToConstant: 95).isActive = true
        let previewGroup = NSStackView(views: [preview])
        previewGroup.orientation = .vertical
        previewGroup.alignment = .width
        expandedViews = [previewGroup, settings, separator, list, files]
        let layout = NSStackView(views: [previewGroup, settings, separator, transport, captions.view, feedback, list, files, captions.controls])
        layout.orientation = .vertical
        layout.alignment = .width
        layout.spacing = 8
        layout.translatesAutoresizingMaskIntoConstraints = false
        content.addSubview(layout)
        settingsWidth = settings.widthAnchor.constraint(equalTo: layout.widthAnchor)
        settingsWidth?.isActive = true
        NSLayoutConstraint.activate([
            layout.topAnchor.constraint(equalTo: content.topAnchor, constant: 12),
            layout.leadingAnchor.constraint(equalTo: content.leadingAnchor, constant: 12),
            layout.trailingAnchor.constraint(equalTo: content.trailingAnchor, constant: -12),
            layout.bottomAnchor.constraint(equalTo: content.bottomAnchor, constant: -12)
        ])
    }

    /// Keep switches and menus in separate columns, including while a model fixes the language.
    private func captureSettings() -> NSStackView {
        let mixer = NSButton(title: "Микшер…", target: self, action: #selector(showMixer))
        mixer.toolTip = "Настроить виртуальные аудиоустройства"
        let switches = [audioOnly, excludePanel, liveText, system, mic]
        let menus = [captureMode, model, language, cleanup]
        for control in switches + menus + [mixer, permissions] {
            control.controlSize = .small
            control.font = .systemFont(ofSize: 12)
        }
        let inputs = settingsColumn()
        for box in switches {
            let row = horizontal([box, NSView()])
            if box === system || box === mic {
                let meter = box === system ? systemLevel : micLevel
                meter.widthAnchor.constraint(equalToConstant: 48).isActive = true
                meter.heightAnchor.constraint(equalToConstant: 8).isActive = true
                row.addArrangedSubview(meter)
            }
            inputs.addArrangedSubview(row)
            row.widthAnchor.constraint(equalTo: inputs.widthAnchor).isActive = true
        }
        let options = settingsColumn()
        let labels = ["Источник", "Модель", "Язык", "Очистка"].map { NSTextField(labelWithString: $0) }
        var labelWidth: CGFloat = 0
        for label in labels {
            label.font = .systemFont(ofSize: 12)
            label.textColor = .secondaryLabelColor
            labelWidth = max(labelWidth, ceil(label.intrinsicContentSize.width))
        }
        for (label, menu) in zip(labels, menus) {
            label.widthAnchor.constraint(equalToConstant: labelWidth).isActive = true
            let row = horizontal([label, menu])
            row.distribution = .fill
            options.addArrangedSubview(row)
            row.widthAnchor.constraint(equalTo: options.widthAnchor).isActive = true
        }
        let utilities = horizontal([mixer, permissions])
        utilities.distribution = .fillEqually
        options.addArrangedSubview(utilities)
        utilities.widthAnchor.constraint(equalTo: options.widthAnchor).isActive = true
        let settings = horizontal([inputs, options])
        settings.distribution = .fill
        settings.spacing = 24
        inputs.heightAnchor.constraint(equalTo: options.heightAnchor).isActive = true
        inputs.widthAnchor.constraint(equalTo: settings.widthAnchor, multiplier: 0.43).isActive = true
        return settings
    }

    /// Use the same row pitch for checkboxes, native popups and actions.
    private func settingsColumn() -> NSStackView {
        let column = NSStackView()
        column.orientation = .vertical
        column.alignment = .width
        column.distribution = .fillEqually
        column.spacing = 4
        column.setContentHuggingPriority(.required, for: .vertical)
        return column
    }

    /// Distinguish the active speech filter by both shape and tint, including with VoiceOver.
    private func updateIcons() {
        let active = speechOnly.state == .on
        let small = compact.state == .on
        speechOnly.image = NSImage(systemSymbolName: active ? "line.3.horizontal.decrease.circle.fill" : "line.3.horizontal.decrease.circle",
                                   accessibilityDescription: "Только речь")
        speechOnly.contentTintColor = active ? .controlAccentColor : .secondaryLabelColor
        speechOnly.toolTip = active ? "Только речь включено · Показать все строки" : "Только речь · Скрыть фоновые пометки, повторы между источниками и текст экрана"
        speechOnly.setAccessibilityLabel("Только речь")
        compact.toolTip = small ? "Развернуть панель" : "Компактный режим"
        compact.image = NSImage(systemSymbolName: small ? "arrow.up.left.and.arrow.down.right" : "arrow.down.right.and.arrow.up.left",
                                accessibilityDescription: compact.toolTip)
        compact.setAccessibilityLabel(compact.toolTip)
    }

    /// Rebuild the view from the same raw cues, including OCR received while filtering.
    @objc private func toggleSpeech() {
        preferences.set(speechOnly.state == .on, forKey: "captureSpeechOnly")
        updateIcons()
        setRows(fullTimeline, follow: phase == .recording)
    }

    /// The compact transport is hidden during recording. Expand from the caption strip.
    @objc private func expandCaptions() {
        compact.state = .off
        toggleCompact()
    }

    /// Keep the transport and both icon actions available in the small floating window.
    @objc private func toggleCompact() {
        guard let window else { return }
        let small = compact.state == .on
        let frame = window.frame
        if small { expandedSize = frame.size }
        preferences.set(small, forKey: "captureCompact")
        permissionPopover.close()
        // Compact mode detaches the settings from their parent stack.
        settingsWidth?.isActive = false
        for view in expandedViews { view.isHidden = small }
        settingsWidth?.isActive = !small
        captions.show(small)
        captions.display(rows)
        status.maximumNumberOfLines = small ? 1 : 3
        let minimum = small ? NSSize(width: 365, height: 210) : NSSize(width: 485, height: 450)
        if small || !captionMode {
            resizePanel(window, to: small ? NSSize(width: 394, height: 242) : expandedSize, minimum: minimum)
        }
        updateIcons()
        updateControls()
    }

    /// Resize from the top-right corner. Keep both layouts within a picker mask.
    private func resizePanel(_ panel: NSWindow, to size: NSSize, minimum: NSSize, anchor: NSRect? = nil) {
        let frame = anchor ?? panel.frame
        var next = NSRect(x: frame.maxX - size.width, y: frame.maxY - size.height, width: size.width, height: size.height)
        if let mask = panelMask, let maximum = savedMaxSize {
            let bounds = mask.panel
            next.size = NSSize(width: min(size.width, bounds.width), height: min(size.height, bounds.height))
            next.origin = NSPoint(x: max(bounds.minX, min(next.minX, bounds.maxX - next.width)),
                                  y: max(bounds.minY, min(next.minY, bounds.maxY - next.height)))
            panel.maxSize = maximum
            panel.minSize = NSSize(width: min(panel.minSize.width, next.width),
                                   height: min(panel.minSize.height, next.height))
            panel.setFrame(next, display: true)
            panel.minSize = next.size
            panel.maxSize = next.size
        } else {
            panel.minSize = minimum
            panel.setFrame(panel.constrainFrameRect(next, to: panel.screen), display: true)
        }
    }

    /// Refresh after returning from Finder and occasionally during a long recording.
    func windowDidBecomeKey(_ notification: Notification) { refreshSpace() }

    private func refreshSpace() {
        guard !checkingSpace else { return }
        checkingSpace = true
        lastSpaceCheck = ProcessInfo.processInfo.systemUptime
        let directory = root
        Task { [weak self] in
            let bytes = await Task.detached(priority: .utility) { CaptureStorage.bytes(in: directory) }.value
            guard let self else { return }
            self.checkingSpace = false
            self.storage.title = bytes.map { size in
                size == 0 ? "0 КБ" : ByteCountFormatter.string(fromByteCount: size, countStyle: .file)
            } ?? "Записи"
        }
    }

    /// Finder owns deletion. Studio never clears a session implicitly.
    @objc private func openStorage() {
        do {
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true,
                                                    attributes: [.posixPermissions: 0o700])
            guard try root.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink == false,
                  NSWorkspace.shared.open(root) else { throw CaptureFailure.storage }
        } catch { updateControls(message: error.localizedDescription) }
    }

    /// Rebuild playback at the same time and keep the original picture in both modes.
    @objc private func switchPlayback() {
        guard let session else { return }
        loadPlayback(session, cleaned: listen.state == .on, preservingTime: true)
    }

    /// Ignore stale loads when a recording is renamed, reopened or replaced during preparation.
    private func loadPlayback(_ session: CaptureSession, cleaned: Bool, preservingTime: Bool) {
        playbackTask?.cancel()
        let previous = player.player
        let time = preservingTime ? previous?.currentTime() ?? .zero : .zero
        let playing = preservingTime && (previous?.rate ?? 0) > 0
        previous?.pause()
        listen.state = cleaned ? .on : .off
        if !preservingTime { player.player = nil }
        playbackTask = Task { [weak self] in
            let item: AVPlayerItem
            do {
                item = try await CapturePlayback.item(for: session, cleaned: cleaned)
            } catch {
                guard !Task.isCancelled else { return }
                self?.listen.state = .off
                self?.recordingNote = "Не удалось открыть очищенный звук. Воспроизводится оригинал."
                item = AVPlayerItem(url: session.media)
            }
            guard !Task.isCancelled, let self else { return }
            let next = AVPlayer(playerItem: item)
            player.player = next
            if time.isNumeric && time > .zero { _ = await next.seek(to: time) }
            guard !Task.isCancelled else { return }
            if playing && window?.isVisible == true { next.play() }
            playbackTask = nil
            updateControls()
        }
        updateControls()
    }

    /// Keep the check separate from starting a recording, including in audio-only mode.
    @objc private func checkPermissions() {
        if permissionPopover.isShown {
            permissionPopover.performClose(nil)
            return
        }
        permissionPopover.behavior = .semitransient
        let access = CapturePermissions()
        access.usesPicker = route == .picker
        if route == .currentDisplay {
            access.choosePicker = { [weak self] in self?.selectSystemCapturePicker() }
        }
        permissionPopover.contentViewController = access
        permissionPopover.show(relativeTo: permissions.bounds, of: permissions, preferredEdge: .minY)
    }

    /// Apply the user's choice through the same path as the source menu.
    private func selectSystemCapturePicker() {
        captureMode.selectItem(at: 0)
        changeCaptureMode()
    }

    @objc private func showMixer() {
        openMixer?()
    }

    private func timelineTable() -> NSScrollView {
        for (id, title, width) in [("time", "Время", 75.0), ("source", "Источник", 95.0), ("text", "Что распознано", 240.0)] {
            let column = NSTableColumn(identifier: NSUserInterfaceItemIdentifier(id))
            column.title = title
            column.width = width
            column.minWidth = id == "text" ? 140 : width
            if id == "text" { column.resizingMask = .autoresizingMask }
            table.addTableColumn(column)
        }
        table.columnAutoresizingStyle = .lastColumnOnlyAutoresizingStyle
        table.usesAlternatingRowBackgroundColors = true
        table.rowHeight = 36
        table.delegate = self
        table.dataSource = self
        let list = NSScrollView()
        list.documentView = table
        list.hasVerticalScroller = true
        list.borderType = .bezelBorder
        return list
    }

    private func horizontal(_ views: [NSView]) -> NSStackView {
        let stack = NSStackView(views: views)
        stack.orientation = .horizontal
        stack.alignment = .centerY
        stack.spacing = 8
        return stack
    }

    private static func meter() -> NSLevelIndicator {
        let level = NSLevelIndicator()
        level.levelIndicatorStyle = .continuousCapacity
        level.minValue = 0
        level.maxValue = 1
        level.warningValue = 0.78
        level.criticalValue = 0.96
        level.setContentHuggingPriority(.required, for: .horizontal)
        return level
    }

    private var route: CaptureRoute {
        CaptureRoute(audioOnly: audioOnly.state == .on, systemAudio: system.state == .on,
                     chooseSource: captureMode.indexOfSelectedItem == 0)
    }

    /// Show GigaAM's fixed language without overwriting the user's Whisper preference.
    private func syncLanguage() {
        let preferred = selectedModel == "gigaam-v4" ? 1 : preferences.integer(forKey: "captureLanguage")
        language.selectItem(at: language.itemArray.indices.contains(preferred) ? preferred : 0)
    }

    /// Do not leave an old permission explanation visible after changing capture mode.
    @objc private func sourceChanged(_ sender: NSControl? = nil) {
        if permissionPopover.isShown { permissionPopover.close() }
        preferences.set(system.state == .on, forKey: "captureSystem")
        preferences.set(mic.state == .on, forKey: "captureMic")
        preferences.set(liveText.state == .on, forKey: "captureOCR")
        preferences.set(excludePanel.state == .on, forKey: "captureExcludePanel")
        preferences.set(captureMode.indexOfSelectedItem, forKey: "captureMode")
        if sender === language {
            preferences.set(language.indexOfSelectedItem, forKey: "captureLanguage")
        }
        if sender === model { syncLanguage() }
        preferences.set(selectedModel, forKey: "captureModel")
        preferences.set(cleanup.indexOfSelectedItem, forKey: "captureCleanup")
        updateControls()
    }

    /// The system picker is a separate phase. Cancelling leaves the last session and files intact.
    @objc private func toggleRecording() {
        if phase == .recording { stopRecording(); return }
        if phase == .selecting { cancelSelection(); return }
        guard phase == .idle, !handlingAudio, let window else { return }
        let selected = [(CaptureSource.system, system.state == .on), (.microphone, mic.state == .on)]
            .filter { $0.1 }.map(\.0)
        let onlyAudio = audioOnly.state == .on
        guard !onlyAudio || !selected.isEmpty else {
            updateControls(message: "Включи системный звук или микрофон.")
            return
        }
        permissionPopover.close()
        switch route {
        case .microphone:
            beginRecording(.microphone, sources: selected, onlyAudio: true)
        case .currentDisplay:
            guard let display = window.screen?.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber else {
                updateControls(message: CaptureFailure.display.localizedDescription)
                return
            }
            let excluded = !onlyAudio && excludePanel.state == .on ? window.windowNumber : nil
            beginRecording(.currentDisplay(display.uint32Value, panelID: excluded),
                           sources: selected, onlyAudio: onlyAudio)
        case .picker:
            phase = .selecting
            updateControls(message: "Выбери окно, приложение или экран в панели macOS.")
            picker = CapturePicker { [weak self] result in
                guard let self, self.phase == .selecting, !self.shuttingDown else { return }
                switch result {
                case .success(let filter):
                    self.beginRecording(.shared(filter), sources: selected, onlyAudio: onlyAudio)
                case .failure(let error):
                    self.cancelSelection(error)
                }
            }
            picker?.present(excluding: window.windowNumber)
        }
    }

    /// Disarm the observer before enabling another request.
    private func cancelSelection(_ error: Error = CancellationError()) {
        releasePicker()
        phase = .idle
        updateControls(message: error is CancellationError ? "Выбор отменён. Запись не началась." : error.localizedDescription)
    }

    /// Leave Control Center sharing active until the selected stream is finished.
    private func releasePicker() {
        picker?.close()
        picker = nil
    }

    /// Freeze the consented target before initializing files and requesting optional microphone access.
    private func beginRecording(_ target: ScreenCaptureRecorder.Target, sources: [CaptureSource], onlyAudio: Bool) {
        phase = .starting
        updateControls(message: onlyAudio ? "Запускаю запись звука…" : "Запускаю захват экрана…")
        startup = Task { await startRecording(target: target, sources: sources, onlyAudio: onlyAudio) }
    }

    @objc private func changeCaptureMode() {
        sourceChanged()
        if audioOnly.state == .off { prepareOCR() }
        if session?.media.isFile != true { showPreview(onlyAudio: audioOnly.state == .on) }
    }

    /// Keep captions on the desktop. Prefer a compositor exclusion, then mask only the selected display.
    private func protectPanel(_ target: ScreenCaptureRecorder.Target, onlyAudio: Bool) async throws -> ScreenCaptureRecorder.Target {
        guard case .shared(let selection) = target else { return target }
        let enabled = excludePanel.state == .on
        var displays: [SCDisplay] = []
        if #available(macOS 15.2, *), enabled, !onlyAudio, selection.style == .display {
            displays = selection.includedDisplays
        }
        let policy = CapturePanelPolicy.forPicker(enabled: enabled, video: !onlyAudio, style: selection.style,
                                                  directAccess: !displays.isEmpty && CGPreflightScreenCaptureAccess(),
                                                  displays: displays.count)
        guard policy != .unchanged else { return target }
        guard let window else { throw CaptureFailure.display }
        if policy == .excludeWindow, let display = displays.first,
           let content = try? await SCShareableContent.currentProcess,
           let filter = CapturePanelPolicy.excludingPanel(window.windowNumber, on: display, windows: content.windows) {
            filter.includeMenuBar = selection.includeMenuBar
            return .shared(filter)
        }
        try Task.checkCancellation()
        let screens = NSScreen.screens
        let screen: NSScreen?
        if displays.count == 1, let display = displays.first {
            screen = screens.first {
                ($0.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber)?.uint32Value == display.displayID
            }
        } else {
            screen = displays.isEmpty && screens.count == 1 ? screens.first : nil
        }
        guard let screen,
              abs(screen.frame.width - selection.contentRect.width) <= 1,
              abs(screen.frame.height - selection.contentRect.height) <= 1 else {
            throw CaptureRequestError(message: "Не удалось определить границы экрана. Выбери «Текущий экран» для записи без панели.")
        }
        lockPanel(window, display: screen)
        return target
    }

    /// Keep a picker-only mask aligned for the whole stream, including its first and last frames.
    private func lockPanel(_ panel: NSWindow, display: NSScreen) {
        savedMaxSize = panel.maxSize
        panel.isMovable = false
        panel.maxSize = panel.frame.size
        panel.minSize = panel.frame.size
        // The fixed mask covers both layouts before the first captured frame.
        let frame = panel.frame
        let expanded = NSRect(x: frame.maxX - expandedSize.width, y: frame.maxY - expandedSize.height,
                              width: expandedSize.width, height: expandedSize.height)
        let bounds = compact.state == .on ? frame.union(panel.constrainFrameRect(expanded, to: display)) : frame
        // AppKit briefly adds the titlebar above the frame when leaving captions.
        let titlebar = panel.frame.height - (panel.contentView?.frame.height ?? panel.frame.height)
        let protected = bounds.union(bounds.offsetBy(dx: 0, dy: max(28, titlebar)))
        panelMask = CapturePanelMask(panel: protected, display: display.frame)
        NotificationCenter.default.addObserver(self, selector: #selector(displayChanged),
            name: NSApplication.didChangeScreenParametersNotification, object: nil)
    }

    /// Stop using obsolete coordinates if macOS reconfigures a display or moves the window.
    @objc private func displayChanged() {
        guard let panelMask else { return }
        panelMask.invalidate()
        captureFailed(CaptureRequestError(message: "Положение панели или экрана изменилось. Запись остановлена."))
    }

    /// An external window manager can move even a pinned panel.
    func windowDidMove(_ notification: Notification) {
        if let panelMask, let frame = window?.frame, !panelMask.panel.contains(frame) { displayChanged() }
    }

    /// A frame change invalidates the same mask as a move.
    func windowDidResize(_ notification: Notification) {
        if let panelMask, let frame = window?.frame, !panelMask.panel.contains(frame) { displayChanged() }
    }

    /// Release the picker mask only after the recorder has stopped accepting frames.
    private func restorePanel() {
        guard let savedMaxSize else { return }
        NotificationCenter.default.removeObserver(self, name: NSApplication.didChangeScreenParametersNotification, object: nil)
        panelMask = nil
        self.savedMaxSize = nil
        window?.maxSize = savedMaxSize
        window?.minSize = compact.state == .on
            ? NSSize(width: 365, height: captionMode ? 166 : 210) : NSSize(width: 485, height: 450)
        window?.isMovable = true
    }

    /// Keep full-display capture from recursively previewing its own floating panel.
    private func startRecording(target: ScreenCaptureRecorder.Target, sources: [CaptureSource], onlyAudio: Bool) async {
        defer { startup = nil }
        do {
            try Task.checkCancellation()
            let target = try await protectPanel(target, onlyAudio: onlyAudio)
            try Task.checkCancellation()
            let targetName: String
            switch target {
            case .microphone: targetName = "Микрофон"
            case .currentDisplay: targetName = "Весь экран"
            case .shared(let filter):
                switch filter.style {
                case .window, .application:
                    var label = filter.style == .window ? "Окно" : "Приложение"
                    if #available(macOS 15.2, *) {
                        let app = filter.style == .window ? filter.includedWindows.first?.owningApplication
                                                         : filter.includedApplications.first
                        if let app { label += " " + app.applicationName }
                    }
                    targetName = label
                default: targetName = "Весь экран"
                }
            }
            let source = onlyAudio && route != .microphone ? "Звук · " + targetName : targetName
            let lang = selectedModel == "gigaam-v4" ? "ru" : ["auto", "ru", "en"][language.indexOfSelectedItem]
            let current = try CaptureSession(root: root, language: lang, sources: sources, audioOnly: onlyAudio,
                                             target: source, model: selectedModel, cleanup: cleanup.indexOfSelectedItem)
            session = current
            pending.removeAll()
            failed.removeAll()
            recordingNote = nil
            speakerWarning = nil
            isolationWarning = nil
            lastSystemStart = nil
            speakerFloor.removeAll()
            lastScreenSave = -5000
            screenOCRUnavailable = false
            setRows([])
            showPreview(onlyAudio: onlyAudio)
            switch target {
            case .shared(let filter) where filter.style == .display:
                previewContainer.isHidden = true
            case .currentDisplay(_, nil):
                previewContainer.isHidden = true
            default: break
            }
            let previewHandler: ((CGImage, Int) -> Void)? = previewContainer.isHidden ? nil :
                { [weak self] image, stamp in self?.preview(image, stamp: stamp) }
            let identity = current.transcript.session
            let ocr = !onlyAudio && liveText.state == .on ? makeScreenOCR(language: current.transcript.language, session: identity) : nil
            let recorder = ScreenCaptureRecorder(destination: current.media, system: sources.contains(.system),
                                                 microphone: sources.contains(.microphone), chunkFolder: current.chunkFolder,
                                                 withScreen: !onlyAudio,
                                                 screenOCR: ocr, panelMask: panelMask,
                                                 preview: previewHandler,
                                                 meter: { [weak self] meter in self?.showMeter(meter) },
                                                 chunk: { [weak self] chunk in
                                                     DispatchQueue.main.async { self?.enqueue(chunk, for: current.transcript.session) }
                                                 }, failure: { [weak self] error in self?.captureFailed(error) })
            self.recorder = recorder
            try await recorder.start(target: target)
            phase = .recording
            if previewHandler == nil && clockOrigin == nil { clockOrigin = ProcessInfo.processInfo.systemUptime }
            startClock()
            updateControls(message: "Идёт запись")
            if shuttingDown || recordingNote != nil { stopRecording() }
        } catch {
            if let recorder { _ = try? await recorder.stop() }
            recorder = nil
            restorePanel()
            releasePicker()
            phase = .idle
            updateControls(message: error.localizedDescription)
        }
    }

    private func makeScreenOCR(language: String, session identity: String) -> ScreenOCRStream {
        ScreenOCRStream(language: language, deliver: { [weak self] lines, stamp in
            DispatchQueue.main.async { self?.receiveScreenText(lines, at: stamp, session: identity) }
        }, failure: { [weak self] in
            DispatchQueue.main.async {
                guard let self, self.session?.transcript.session == identity else { return }
                self.screenOCRUnavailable = true
                self.updateControls()
            }
        })
    }

    /// Keep visible changes on the same clock as both audio sources and checkpoint periodically.
    private func receiveScreenText(_ lines: [String], at stamp: Int, session identity: String) {
        guard session?.transcript.session == identity else { return }
        let text = String(lines.joined(separator: " · ").prefix(1500))
        let cue = CaptureCue(startMs: stamp, endMs: nil, text: text, source: "screen")
        if session?.transcript.screenUpdates == nil { session?.transcript.screenUpdates = [] }
        session?.transcript.screenUpdates?.append(cue)
        screenOCRUnavailable = false
        let index = fullTimeline.lastIndex { $0.startMs <= stamp }.map { $0 + 1 } ?? 0
        fullTimeline.insert(cue, at: index)
        if speechOnly.state == .off {
            rows = fullTimeline
            table.insertRows(at: IndexSet(integer: index), withAnimation: [])
            if phase == .recording { table.scrollRowToVisible(index) }
        }
        if stamp - lastScreenSave >= 5000 {
            lastScreenSave = stamp
            persistProgress()
        }
        updateControls()
    }

    /// A stop from the macOS menu bar still goes through normal file finalization.
    private func captureFailed(_ error: Error) {
        let failure = error as NSError
        let userStopped = failure.domain == SCStreamErrorDomain && failure.code == SCStreamError.Code.userStopped.rawValue
        if !userStopped {
            recordingNote = error.localizedDescription
        } else if phase == .starting {
            // A stop while starting must also finish the recorder as soon as it becomes ready.
            recordingNote = "Запись остановлена через macOS."
        }
        if phase == .recording { stopRecording() }
    }

    /// Stop capture immediately and let persisted audio windows finish independently.
    private func stopRecording() {
        guard phase == .recording, let recorder else { return }
        phase = .stopping
        clockTimer?.invalidate()
        clockTimer = nil
        updateControls(message: session?.isAudioOnly == true ? "Сохраняю звук…" : "Сохраняю видео…")
        stopping = Task {
            defer { stopping = nil }
            do {
                let losses = try await recorder.stop()
                restorePanel()
                session?.transcript.losses = losses
                if !losses.isEmpty && recordingNote == nil {
                    recordingNote = "В записи есть пропуски кадров или звука."
                }
                if let session {
                    if !session.transcript.sources.isEmpty {
                        updateControls(message: "Сохраняю очищенные дорожки…")
                        do {
                            if try await client.cleanAudio(session.transcript.session) {
                                isolationWarning = fallbackNote
                            }
                        }
                        catch { recordingNote = "Оригинал сохранён. Не удалось сохранить очищенный звук." }
                    }
                    showPlayback(session)
                    refreshSpace()
                }
            } catch {
                recordingNote = error.localizedDescription
            }
            self.recorder = nil
            restorePanel()
            releasePicker()
            phase = .idle
            persistProgress()
            updateControls()
        }
    }

    /// Stop the stream and finalize its movie before the app releases the owned backend.
    func shutdown() async {
        shuttingDown = true
        if phase == .selecting { cancelSelection() }
        startup?.cancel()
        if let startup { await startup.value }
        if phase == .recording { stopRecording() }
        if let stopping { await stopping.value }
    }

    private func enqueue(_ chunk: CaptureChunk, for identity: String) {
        guard session?.transcript.session == identity else { return }
        pending.append(chunk)
        if !shuttingDown { drain() }
    }

    /// Admit just one recognition request. Pending sound stays on disk even if Studio quits.
    private func drain() {
        guard !handlingAudio, !pending.isEmpty, let session else { return }
        handlingAudio = true
        Task {
            while !pending.isEmpty && !shuttingDown {
                // Allow the paired screen-audio callback to arrive before recognizing the microphone.
                if cleanup.indexOfSelectedItem == 4, session.transcript.sources.contains(.system),
                   let first = pending.first, first.source == .microphone,
                   lastSystemStart.map({ abs($0 - first.startMs) > 500 }) ?? true {
                    if pending.count == 1 && phase == .recording {
                        try? await Task.sleep(nanoseconds: 150_000_000)
                    }
                    guard !shuttingDown, !pending.isEmpty else { break }
                    if let paired = pending.firstIndex(where: {
                        $0.source == .system && abs($0.startMs - first.startMs) <= 500
                    }) { pending.swapAt(0, paired) }
                }
                let chunk = pending.removeFirst()
                do {
                    let reply = try await client.recognize(chunk, language: session.transcript.language,
                                                         diarizeSession: session.transcript.session,
                                                         speakerFloor: speakerFloor[chunk.source, default: 0],
                                                         model: selectedModel, cleanup: cleanup.indexOfSelectedItem)
                    if chunk.source == .system { lastSystemStart = chunk.startMs }
                    if reply.isolation == "unavailable" { isolationWarning = fallbackNote }
                    try commit(reply.segments, from: chunk)
                    if !reply.segments.isEmpty { speakerWarning = reply.speakerWarning }
                } catch {
                    failed.insert(chunk.id)
                    if recordingNote == nil { recordingNote = error.localizedDescription }
                }
                updateControls()
            }
            handlingAudio = false
            persistProgress()
            updateControls()
        }
    }

    private func commit(_ cues: [CaptureCue], from chunk: CaptureChunk) throws {
        guard var current = session else { return }
        current.transcript.segments.append(contentsOf: cues)
        current.transcript.segments.sort { ($0.startMs, $0.source ?? "") < ($1.startMs, $1.source ?? "") }
        current.transcript.processed.insert(chunk.id)
        try current.save()
        session = current
        if let highest = cues.compactMap(\.speaker).max() {
            speakerFloor[chunk.source] = max(speakerFloor[chunk.source, default: 0], highest)
        }
        try? FileManager.default.removeItem(at: chunk.url)
        setRows(current.transcript.timeline, follow: phase == .recording)
    }

    private func persistProgress() {
        guard var current = session else { return }
        current.transcript.complete = phase == .idle && current.media.isFile
            && !handlingAudio && pending.isEmpty && failed.isEmpty && current.transcript.losses.isEmpty
        do {
            try current.save()
            if phase == .idle && current.media.isFile && !handlingAudio && pending.isEmpty {
                let previous = current.folder
                try current.finishName()
                if previous != current.folder { showPlayback(current) }
            }
            session = current
        } catch { recordingNote = error.localizedDescription }
    }

    @objc private func openRecording() {
        guard phase == .idle, !handlingAudio, let window else { return }
        let picker = NSOpenPanel()
        picker.directoryURL = root
        picker.canChooseDirectories = true
        picker.canChooseFiles = false
        picker.allowsMultipleSelection = false
        picker.prompt = "Открыть запись"
        picker.beginSheetModal(for: window) { [weak self] result in
            guard let self, result == .OK, let chosen = picker.url else { return }
            do {
                let saved = try CaptureSession(root: root, selected: chosen)
                let unread = try saved.pending()
                session = saved
                pending.removeAll()
                failed = Set(unread.map(\.id))
                speakerWarning = nil
                isolationWarning = nil
                lastSystemStart = nil
                speakerFloor.removeAll()
                for cue in saved.transcript.segments {
                    if let name = cue.source, let source = CaptureSource(rawValue: name), let number = cue.speaker {
                        speakerFloor[source] = max(speakerFloor[source, default: 0], number)
                    }
                }
                recordingNote = saved.transcript.losses.isEmpty ? nil : "В записи есть пропуски."
                setRows(saved.transcript.timeline)
                showPlayback(saved)
                updateControls()
            } catch { updateControls(message: error.localizedDescription) }
        }
    }

    @objc private func revealFiles() {
        guard let session, session.media.isFile else { return }
        NSWorkspace.shared.activateFileViewerSelecting([session.media, session.text, session.cleanAudio].filter { $0.isFile })
    }

    @objc private func retrySpeech() {
        guard phase == .idle, !handlingAudio, let session else { return }
        do {
            pending = try session.pending()
            failed.removeAll()
            recordingNote = nil
            drain()
            updateControls()
        } catch { updateControls(message: error.localizedDescription) }
    }

    /// Request one analysis for both saved files and let each observation seek the same movie.
    @objc private func analyzeRecording() {
        guard phase == .idle, !handlingAudio, let current = session, current.video.isFile else { return }
        phase = .analyzing
        updateControls(message: "Сопоставляю реплики с кадрами и анализирую текст на экране…")
        Task {
            defer { phase = .idle; updateControls() }
            do {
                let review = try await client.analyze(current.transcript.session)
                setRows(review.rows)
                if review.visualStatus != "ok" {
                    recordingNote = "Анализ экрана: \(review.visualStatus == "partial" ? "доступен частично" : "недоступен")."
                } else if failed.isEmpty && current.transcript.losses.isEmpty {
                    recordingNote = "Анализ готов. Нажми строку, чтобы перейти к кадру."
                }
            } catch { recordingNote = error.localizedDescription }
        }
    }

    /// Leave the caption history and a single bottom strip while recording in compact mode.
    private func updateCaptionMode() {
        let active = compact.state == .on && (phase == .recording || phase == .starting || phase == .stopping)
        captions.stop.isEnabled = phase == .recording
        guard let window, active != captionMode else { return }
        captionMode = active
        for view in captionHiddenViews { view.isHidden = active }
        captions.stop.isHidden = !active
        captions.expand.isHidden = !active
        let frame = window.frame
        if active { compactHeight = frame.height }
        window.titleVisibility = active ? .hidden : .visible
        window.titlebarAppearsTransparent = active
        window.isMovableByWindowBackground = active
        for button in [NSWindow.ButtonType.closeButton, .miniaturizeButton, .zoomButton] {
            window.standardWindowButton(button)?.isHidden = active
        }
        if active { window.styleMask.insert(.fullSizeContentView) }
        else { window.styleMask.remove(.fullSizeContentView) }
        if compact.state == .on {
            let height = active ? max(166, frame.height - 76) : compactHeight
            resizePanel(window, to: NSSize(width: frame.width, height: height),
                        minimum: NSSize(width: 365, height: active ? 166 : 210), anchor: frame)
        } else {
            resizePanel(window, to: expandedSize, minimum: NSSize(width: 485, height: 450), anchor: frame)
        }
    }

    /// Keep a second way to stop the recording even if the caption panel is covered.
    private func updateStopMenu() {
        guard phase == .recording else {
            if let command = stopMenuCommand { command.menu?.removeItem(command) }
            stopMenuCommand = nil
            return
        }
        guard stopMenuCommand == nil,
              let menu = NSApp.mainMenu?.items.first(where: { $0.submenu?.title == "View" })?.submenu else { return }
        let command = NSMenuItem(title: "Остановить запись экрана", action: #selector(toggleRecording), keyEquivalent: "")
        command.target = self
        menu.addItem(command)
        stopMenuCommand = command
    }

    /// Synchronize available actions and live feedback with the recording lifecycle.
    private func updateControls(message: String? = nil) {
        updateCaptionMode()
        updateStopMenu()
        let idle = phase == .idle
        let ready = idle && !handlingAudio
        let saved = session?.media.isFile == true
        switch phase {
        case .selecting: record.title = "Отменить выбор"
        case .recording: record.title = "Остановить"
        case .starting: record.title = "Запускаю…"
        case .stopping: record.title = "Сохраняю…"
        default: record.title = route == .picker ? "Выбрать и записать…" : "Записать"
        }
        record.bezelColor = phase == .recording ? .systemRed : .controlAccentColor
        let missingInput = route == .microphone && mic.state == .off
        record.isEnabled = (ready && !missingInput) || phase == .recording || phase == .selecting
        captureMode.isEnabled = ready && route != .microphone
        excludePanel.isEnabled = ready && audioOnly.state == .off
        permissions.isEnabled = idle
        open.isEnabled = ready
        folder.isEnabled = saved && ready
        listen.isEnabled = playbackTask == nil
        listen.isHidden = !ready || compact.state == .on || session?.cleanAudio.isFile != true
        listen.toolTip = listen.state == .on ? "Вернуться к оригиналу" : "Слушать очищенный звук"
        listen.image = NSImage(systemSymbolName: listen.state == .on ? "headphones.circle.fill" : "headphones.circle",
                               accessibilityDescription: listen.toolTip)
        listen.setAccessibilityLabel(listen.toolTip)
        analyze.isEnabled = saved && ready && session?.isAudioOnly == false
        retry.isHidden = failed.isEmpty
        retry.isEnabled = saved && ready
        for control in [system, mic, audioOnly, model, cleanup] as [NSControl] { control.isEnabled = ready }
        language.isEnabled = ready && selectedModel != "gigaam-v4"
        if compact.state == .on {
            var inputs: [String] = []
            if audioOnly.state == .off { inputs.append("Экран") }
            if system.state == .on { inputs.append("Система") }
            if mic.state == .on { inputs.append("Микрофон") }
            window?.title = inputs.isEmpty ? "Нет источника" : inputs.joined(separator: " + ")
        } else { window?.title = "Запись экрана" }
        liveText.isEnabled = ready && audioOnly.state == .off
        if let message { status.stringValue = message }
        else if phase == .recording {
            var screenStatus = ""
            if audioOnly.state == .off && liveText.state == .on && screenOCRWarming { screenStatus = " · OCR экрана запускается…" }
            if screenOCRUnavailable { screenStatus = " · OCR экрана временно недоступен" }
            if let warning = isolationWarning ?? speakerWarning { screenStatus = " · " + warning }
            status.stringValue = "Идёт запись" + (handlingAudio ? " · Распознаю речь…" : "") + screenStatus
        } else if phase == .idle && handlingAudio {
            status.stringValue = "Запись сохранена. Дописываю транскрипцию…"
        } else if idle {
            var readyMessage = "Готово к записи текущего экрана."
            if route == .picker { readyMessage = "Выбери окно или экран при старте записи." }
            if route == .microphone { readyMessage = "Только микрофон. Экран не захватывается." }
            if screenOCRWarming && audioOnly.state == .off { readyMessage = "Подготавливаю OCR экрана…" }
            if missingInput { readyMessage = "Включи системный звук или микрофон." }
            status.stringValue = recordingNote ?? isolationWarning ?? speakerWarning ?? (saved ? "Запись сохранена." : readyMessage)
        }
    }

    private func preview(_ image: CGImage, stamp: Int) {
        screen.image = NSImage(cgImage: image, size: .zero)
        if clockOrigin == nil { clockOrigin = ProcessInfo.processInfo.systemUptime - Double(stamp) / 1000 }
    }

    private func showMeter(_ meter: CaptureMeter) {
        let view = meter.source == .system ? systemLevel : micLevel
        view.doubleValue = sqrt(meter.peak)
        lastSound[meter.source] = ProcessInfo.processInfo.systemUptime
    }

    /// Keep elapsed time and audio meters accurate while a static display stops delivering frames.
    private func startClock() {
        if clockOrigin == nil { clockOrigin = ProcessInfo.processInfo.systemUptime }
        let timer = Timer(timeInterval: 0.2, target: self, selector: #selector(tickClock),
                          userInfo: nil, repeats: true)
        clockTimer = timer
        RunLoop.main.add(timer, forMode: .common)
    }

    @objc private func tickClock() {
        guard let clockOrigin, phase == .recording else { return }
        let now = ProcessInfo.processInfo.systemUptime
        if now - lastSpaceCheck >= 15 { refreshSpace() }
        let elapsed = now - clockOrigin
        clock.stringValue = Self.timecode(Int(elapsed * 1000))
        if now - lastSound[.system, default: 0] > 0.5 { systemLevel.doubleValue = 0 }
        if now - lastSound[.microphone, default: 0] > 0.5 { micLevel.doubleValue = 0 }
        if elapsed >= Double(CaptureSession.maximumSeconds) { captureFailed(CaptureFailure.duration) }
    }

    private func showPreview(onlyAudio: Bool) {
        playbackTask?.cancel()
        playbackTask = nil
        player.player?.pause()
        player.player = nil
        player.isHidden = true
        screen.image = nil
        screen.isHidden = false
        previewHeight?.constant = 215
        previewMinimum?.constant = 120
        previewContainer.isHidden = onlyAudio
        clock.stringValue = "00:00"
        clockOrigin = nil
        lastSound.removeAll()
        systemLevel.doubleValue = 0
        micLevel.doubleValue = 0
    }

    /// Prefer the saved cleanup setting, independently of the next recording's controls.
    private func showPlayback(_ session: CaptureSession) {
        previewContainer.isHidden = false
        previewHeight?.constant = session.isAudioOnly ? 58 : 215
        previewMinimum?.constant = session.isAudioOnly ? 48 : 120
        screen.isHidden = true
        player.isHidden = false
        let cleaned = (session.transcript.cleanup ?? 0) > 0 && session.cleanAudio.isFile
        loadPlayback(session, cleaned: cleaned, preservingTime: false)
        systemLevel.doubleValue = 0
        micLevel.doubleValue = 0
    }

    private func setRows(_ newRows: [CaptureCue], follow: Bool = false) {
        fullTimeline = newRows
        rows = speechOnly.state == .on ? CaptureSpeech.visible(newRows) : newRows
        if compact.state == .on { captions.display(rows) }
        table.reloadData()
        if follow && !rows.isEmpty { table.scrollRowToVisible(rows.count - 1) }
    }

    private static func timecode(_ ms: Int) -> String {
        String(format: "%02d:%02d.%03d", ms / 60_000, ms / 1000 % 60, ms % 1000)
    }

    func numberOfRows(in tableView: NSTableView) -> Int { rows.count }

    func tableView(_ tableView: NSTableView, viewFor column: NSTableColumn?, row: Int) -> NSView? {
        guard let column else { return nil }
        let cue = rows[row]
        let label = (tableView.makeView(withIdentifier: column.identifier, owner: nil) as? NSTextField)
            ?? NSTextField(wrappingLabelWithString: "")
        label.identifier = column.identifier
        label.maximumNumberOfLines = 2
        switch column.identifier.rawValue {
        case "time":
            label.stringValue = Self.timecode(cue.startMs)
            label.font = .monospacedDigitSystemFont(ofSize: 11, weight: .regular)
        case "source":
            switch cue.source {
            case "system": label.stringValue = "Система"
            case "microphone": label.stringValue = "Микрофон"
            default: label.stringValue = "Экран"
            }
            if cue.overlap == true { label.stringValue += " · Наложение" }
            else if let speaker = cue.speaker { label.stringValue += " · Голос \(speaker)" }
        default: label.stringValue = cue.text
        }
        label.toolTip = label.stringValue
        return label
    }

    func tableViewSelectionDidChange(_ notification: Notification) {
        let index = table.selectedRow
        guard rows.indices.contains(index), let player = player.player else { return }
        player.seek(to: CMTime(value: Int64(rows[index].startMs), timescale: 1000),
                    toleranceBefore: .zero, toleranceAfter: .zero)
    }

    func windowShouldClose(_ sender: NSWindow) -> Bool {
        if phase == .selecting { cancelSelection() }
        if phase == .recording { stopRecording(); return false }
        if phase == .starting || phase == .stopping { return false }
        player.player?.pause()
        sender.orderOut(nil)
        return false
    }
}

private extension URL {
    var isFile: Bool {
        guard let info = try? resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey]) else { return false }
        return info.isRegularFile == true && info.isSymbolicLink != true
    }
}
