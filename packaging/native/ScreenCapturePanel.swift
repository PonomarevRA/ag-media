import AppKit
import AVKit

/// User-owned recording panel with live preview and a seekable joint timeline.
@available(macOS 15, *)
@MainActor
final class ScreenCapturePanel: NSWindowController, NSWindowDelegate, NSTableViewDataSource, NSTableViewDelegate {
    var openMixer: (() -> Void)?
    private enum Phase { case idle, starting, recording, stopping, analyzing }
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
    private let systemLevel = ScreenCapturePanel.meter()
    private let micLevel = ScreenCapturePanel.meter()
    private let language = NSPopUpButton()
    private let table = NSTableView()
    private let record = NSButton(title: "Записать", target: nil, action: nil)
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
        let panel = NSPanel(contentRect: NSRect(x: 0, y: 0, width: 510, height: 570),
                            styleMask: [.titled, .closable, .resizable, .utilityWindow], backing: .buffered, defer: false)
        super.init(window: panel)
        panel.title = "Запись экрана"
        panel.minSize = NSSize(width: 485, height: 450)
        panel.isFloatingPanel = true
        panel.hidesOnDeactivate = false
        panel.isReleasedWhenClosed = false
        panel.delegate = self
        assemble(panel)
        updateControls()
        panel.center()
    }

    required init?(coder: NSCoder) { nil }

    /// Open directly in audio mode before any Vision warm-up has been requested.
    func selectAudioOnly() {
        guard phase == .idle, !handlingAudio else { return }
        audioOnly.state = .on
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
        height.priority = .defaultHigh
        let minimum = preview.heightAnchor.constraint(greaterThanOrEqualToConstant: 120)
        NSLayoutConstraint.activate([height, minimum])
        previewHeight = height
        previewMinimum = minimum

        system.state = .on
        mic.state = .on
        liveText.state = .on
        liveText.toolTip = "Распознавать текст, когда меняется содержимое экрана"
        audioOnly.target = self
        audioOnly.action = #selector(changeCaptureMode)
        audioOnly.toolTip = "Записывать и расшифровывать звук с разделением голосов"
        clock.font = .monospacedDigitSystemFont(ofSize: 12, weight: .semibold)
        systemLevel.setAccessibilityLabel("Уровень системного звука")
        micLevel.setAccessibilityLabel("Уровень микрофона")
        language.addItems(withTitles: ["Авто", "Русский", "English"])
        language.setAccessibilityLabel("Язык речи")
        let sources = horizontal([system, systemLevel, mic, micLevel, language])
        let mixer = NSButton(title: "Микшер…", target: self, action: #selector(showMixer))
        sources.addArrangedSubview(mixer)
        for meter in [systemLevel, micLevel] { meter.widthAnchor.constraint(equalToConstant: 37).isActive = true }

        for (button, action) in [(record, #selector(toggleRecording)), (open, #selector(openRecording)),
                                 (folder, #selector(revealFiles)), (retry, #selector(retrySpeech)),
                                 (analyze, #selector(analyzeRecording))] {
            button.target = self
            button.action = action
            button.bezelStyle = .rounded
        }
        let files = horizontal([open, folder, NSView(), retry, analyze])
        let recording = horizontal([record, clock, NSView(), audioOnly, liveText])
        status.font = .systemFont(ofSize: NSFont.smallSystemFontSize)
        status.textColor = .secondaryLabelColor
        status.maximumNumberOfLines = 3

        let list = timelineTable()
        list.heightAnchor.constraint(greaterThanOrEqualToConstant: 95).isActive = true
        let layout = NSStackView(views: [preview, sources, recording, status, list, files])
        layout.orientation = .vertical
        layout.alignment = .width
        layout.spacing = 9
        layout.translatesAutoresizingMaskIntoConstraints = false
        content.addSubview(layout)
        NSLayoutConstraint.activate([
            layout.topAnchor.constraint(equalTo: content.topAnchor, constant: 12),
            layout.leadingAnchor.constraint(equalTo: content.leadingAnchor, constant: 12),
            layout.trailingAnchor.constraint(equalTo: content.trailingAnchor, constant: -12),
            layout.bottomAnchor.constraint(equalTo: content.bottomAnchor, constant: -12)
        ])
    }

    @objc private func showMixer() {
        openMixer?()
    }

    private func timelineTable() -> NSScrollView {
        for (id, title, width) in [("time", "Время", 75.0), ("source", "Источник", 95.0), ("text", "Что распознано", 240.0)] {
            let column = NSTableColumn(identifier: NSUserInterfaceItemIdentifier(id))
            column.title = title
            column.width = width
            column.minWidth = width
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
        stack.spacing = 6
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

    @objc private func toggleRecording() {
        if phase == .recording { stopRecording(); return }
        guard phase == .idle, !handlingAudio, let window else { return }
        let display = (window.screen?.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber)?.uint32Value
            ?? CGMainDisplayID()
        let selected = [(CaptureSource.system, system.state == .on), (.microphone, mic.state == .on)]
            .filter { $0.1 }.map(\.0)
        let onlyAudio = audioOnly.state == .on
        guard !onlyAudio || !selected.isEmpty else {
            updateControls(message: "Включи системный звук или микрофон.")
            return
        }
        phase = .starting
        updateControls(message: onlyAudio ? "Запускаю запись звука…" : "Запускаю захват экрана…")
        let panelID = window.windowNumber
        startup = Task { await startRecording(display: display, panelID: panelID, sources: selected, onlyAudio: onlyAudio) }
    }

    @objc private func changeCaptureMode() {
        updateControls()
        if audioOnly.state == .off { prepareOCR() }
        if session?.media.isFile != true { showPreview(onlyAudio: audioOnly.state == .on) }
    }

    private func startRecording(display: CGDirectDisplayID, panelID: Int, sources: [CaptureSource], onlyAudio: Bool) async {
        defer { startup = nil }
        do {
            let current = try CaptureSession(root: root, language: ["auto", "ru", "en"][language.indexOfSelectedItem],
                                             sources: sources, audioOnly: onlyAudio)
            session = current
            pending.removeAll()
            failed.removeAll()
            recordingNote = nil
            speakerWarning = nil
            speakerFloor.removeAll()
            lastScreenSave = -5000
            screenOCRUnavailable = false
            setRows([])
            showPreview(onlyAudio: onlyAudio)
            let identity = current.transcript.session
            let ocr = !onlyAudio && liveText.state == .on ? makeScreenOCR(language: current.transcript.language, session: identity) : nil
            let recorder = ScreenCaptureRecorder(destination: current.media, system: sources.contains(.system),
                                                 microphone: sources.contains(.microphone), chunkFolder: current.chunkFolder,
                                                 withScreen: !onlyAudio,
                                                 screenOCR: ocr,
                                                 preview: { [weak self] image, stamp in self?.preview(image, stamp: stamp) },
                                                 meter: { [weak self] meter in self?.showMeter(meter) },
                                                 chunk: { [weak self] chunk in
                                                     DispatchQueue.main.async { self?.enqueue(chunk, for: current.transcript.session) }
                                                 }, failure: { [weak self] error in self?.captureFailed(error) })
            self.recorder = recorder
            try await recorder.start(displayID: display, panelID: panelID)
            phase = .recording
            startClock()
            updateControls(message: "Идёт запись")
            if shuttingDown || recordingNote != nil { stopRecording() }
        } catch {
            if let recorder { _ = try? await recorder.stop() }
            recorder = nil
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
        let index = rows.lastIndex { $0.startMs <= stamp }.map { $0 + 1 } ?? 0
        rows.insert(cue, at: index)
        table.insertRows(at: IndexSet(integer: index), withAnimation: [])
        if phase == .recording { table.scrollRowToVisible(index) }
        if stamp - lastScreenSave >= 5000 {
            lastScreenSave = stamp
            persistProgress()
        }
        updateControls()
    }

    private func captureFailed(_ error: Error) {
        recordingNote = error.localizedDescription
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
                session?.transcript.losses = losses
                if !losses.isEmpty && recordingNote == nil {
                    recordingNote = "В записи есть пропуски кадров или звука."
                }
                if let session { showPlayback(session) }
            } catch {
                recordingNote = error.localizedDescription
            }
            self.recorder = nil
            phase = .idle
            persistProgress()
            updateControls()
        }
    }

    /// Stop the stream and finalize its movie before the app releases the owned backend.
    func shutdown() async {
        shuttingDown = true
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
                let chunk = pending.removeFirst()
                do {
                    let reply = try await client.recognize(chunk, language: session.transcript.language,
                                                         diarizeSession: session.isAudioOnly ? session.transcript.session : nil,
                                                         speakerFloor: speakerFloor[chunk.source, default: 0])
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
        NSWorkspace.shared.activateFileViewerSelecting([session.media, session.text])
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

    private func updateControls(message: String? = nil) {
        let idle = phase == .idle
        let ready = idle && !handlingAudio
        let saved = session?.media.isFile == true
        record.title = phase == .recording ? "Остановить" : "Записать"
        record.isEnabled = ready || phase == .recording
        open.isEnabled = ready
        folder.isEnabled = saved
        analyze.isEnabled = saved && ready && session?.isAudioOnly == false
        retry.isHidden = failed.isEmpty
        retry.isEnabled = saved && ready
        for control in [system, mic, audioOnly, language] as [NSControl] { control.isEnabled = ready }
        liveText.isEnabled = ready && audioOnly.state == .off
        if let message { status.stringValue = message }
        else if phase == .recording {
            var screenStatus = ""
            if audioOnly.state == .off && liveText.state == .on && screenOCRWarming { screenStatus = " · OCR экрана запускается…" }
            if screenOCRUnavailable { screenStatus = " · OCR экрана временно недоступен" }
            if let speakerWarning { screenStatus = " · " + speakerWarning }
            status.stringValue = "Идёт запись" + (handlingAudio ? " · Распознаю речь…" : "") + screenStatus
        } else if phase == .idle && handlingAudio {
            status.stringValue = "Запись сохранена. Дописываю транскрипцию…"
        } else if idle {
            let readyMessage = screenOCRWarming ? "Подготавливаю OCR экрана…" : "Выбери источники звука и начни запись."
            status.stringValue = recordingNote ?? speakerWarning ?? (saved ? "Запись сохранена." : readyMessage)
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
        let elapsed = now - clockOrigin
        clock.stringValue = Self.timecode(Int(elapsed * 1000))
        if now - lastSound[.system, default: 0] > 0.5 { systemLevel.doubleValue = 0 }
        if now - lastSound[.microphone, default: 0] > 0.5 { micLevel.doubleValue = 0 }
        if elapsed >= Double(CaptureSession.maximumSeconds) { captureFailed(CaptureFailure.duration) }
    }

    private func showPreview(onlyAudio: Bool) {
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

    private func showPlayback(_ session: CaptureSession) {
        previewContainer.isHidden = false
        previewHeight?.constant = session.isAudioOnly ? 58 : 215
        previewMinimum?.constant = session.isAudioOnly ? 48 : 120
        screen.isHidden = true
        player.isHidden = false
        player.player = AVPlayer(url: session.media)
        systemLevel.doubleValue = 0
        micLevel.doubleValue = 0
    }

    private func setRows(_ newRows: [CaptureCue], follow: Bool = false) {
        rows = newRows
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
        if phase == .recording { stopRecording(); return false }
        if phase == .starting || phase == .stopping { return false }
        player.player?.pause()
        sender.orderOut(nil)
        return false
    }
}

private extension URL {
    var isFile: Bool { (try? resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true }
}
