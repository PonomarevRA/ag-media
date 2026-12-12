import AppKit
import CoreAudio

/// Compact control surface for the live routes; closing the panel keeps the mixer active.
@MainActor
final class VirtualMixerPanel: NSWindowController {
    private let mixer: VirtualAudioMixer
    private let incomingStatus = NSTextField(labelWithString: "")
    private let outgoingStatus = NSTextField(labelWithString: "")
    private let latency = NSTextField(labelWithString: "Изоляция голоса добавляет от 1 с задержки на каждый поток.")
    private let input = NSPopUpButton()
    private let output = NSPopUpButton()
    private let incoming = NSPopUpButton()
    private let outgoing = NSPopUpButton()
    private let systemLevel = VirtualMixerPanel.meter("Уровень входящего звука")
    private let micLevel = VirtualMixerPanel.meter("Уровень исходящего звука")
    private let status = NSTextField(wrappingLabelWithString: "")
    private let toggle = NSButton(title: "Запустить", target: nil, action: nil)
    private let refresh = NSButton(title: "Обновить устройства", target: nil, action: nil)
    private let install = NSButton(title: "Установить драйвер…", target: nil, action: nil)
    private var inputs: [MixerDevices.Device] = []
    private var outputs: [MixerDevices.Device] = []
    private var startup: Task<Void, Never>?
    private var timer: Timer?
    private var nextDeviceCheck: TimeInterval = 0
    private let preferences = UserDefaults.standard

    init(origin: URL, token: String) {
        mixer = VirtualAudioMixer(origin: origin, token: token)
        let panel = NSPanel(contentRect: NSRect(x: 0, y: 0, width: 600, height: 316),
                            styleMask: [.titled, .closable, .utilityWindow], backing: .buffered, defer: false)
        super.init(window: panel)
        panel.title = "Виртуальный микшер"
        panel.isReleasedWhenClosed = false
        panel.hidesOnDeactivate = false
        assemble(panel)
        panel.center()
    }

    required init?(coder: NSCoder) { nil }

    /// Refresh attached devices and heal a stale routing session when opening the controls.
    func present() {
        if !mixer.running && startup == nil {
            do {
                try mixer.recover()
                reloadDevices()
            } catch {
                reloadDevices()
                if MixerDevices.driverReady { status.stringValue = error.localizedDescription }
            }
        }
        showWindow(nil)
        window?.makeKeyAndOrderFront(nil)
    }

    /// Cancel a pending permission request before restoring the OS defaults on app exit.
    func shutdown() {
        startup?.cancel()
        timer?.invalidate()
        mixer.stop()
    }

    /// Restore the two independent cleanup menus and show the delay before starting a route.
    private func assemble(_ panel: NSPanel) {
        let content = NSView()
        panel.contentView = content
        let fromApps = NSTextField(labelWithString: "Приложения → AG Media — Наушники → вывод")
        let toApps = NSTextField(labelWithString: "Микрофон → AG Media — Микрофон → приложения")
        for text in [fromApps, toApps, incomingStatus, outgoingStatus, latency] {
            text.font = .systemFont(ofSize: 12, weight: .medium)
            text.textColor = .secondaryLabelColor
        }
        output.setAccessibilityLabel("Физические наушники или динамики")
        input.setAccessibilityLabel("Физический микрофон")
        systemLevel.widthAnchor.constraint(equalToConstant: 42).isActive = true
        micLevel.widthAnchor.constraint(equalToConstant: 42).isActive = true
        incoming.setAccessibilityLabel("Шумоподавление входящего потока")
        outgoing.setAccessibilityLabel("Шумоподавление исходящего потока")
        for (button, channel) in [(incoming, "Incoming"), (outgoing, "Outgoing")] {
            button.addItems(withTitles: MixerCleanup.allCases.map(\.title))
            let old = preferences.bool(forKey: "mixerSuppress" + channel)
            let level = preferences.object(forKey: "mixerLevel" + channel) as? Int ?? (old ? 1 : 0)
            button.selectItem(at: MixerCleanup(rawValue: level)?.rawValue ?? 0)
            button.toolTip = "Изоляция голоса обрабатывает звук локально блоками по 1 с. При сбое связи поток замолкает."
            button.setContentCompressionResistancePriority(.required, for: .horizontal)
            button.target = self
            button.action = #selector(changeSuppression)
        }
        status.font = .systemFont(ofSize: 12)
        status.textColor = .secondaryLabelColor
        status.maximumNumberOfLines = 3
        for (button, action) in [(toggle, #selector(toggleRouting)), (refresh, #selector(reloadDevices)),
                                 (install, #selector(installDriver))] {
            button.target = self
            button.action = action
            button.bezelStyle = .rounded
        }
        toggle.keyEquivalent = "\r"
        let buttons = row([install, refresh, NSView(), toggle])
        updateIsolationStatus()
        let layout = NSStackView(views: [
            row([fromApps, incomingStatus]), row([output, systemLevel, incoming]), divider(),
            row([toApps, outgoingStatus]), row([input, micLevel, outgoing]), divider(),
            latency, status, buttons
        ])
        layout.orientation = .vertical
        layout.alignment = .leading
        layout.spacing = 10
        layout.translatesAutoresizingMaskIntoConstraints = false
        content.addSubview(layout)
        for view in layout.arrangedSubviews { view.widthAnchor.constraint(equalTo: layout.widthAnchor).isActive = true }
        NSLayoutConstraint.activate([
            layout.leadingAnchor.constraint(equalTo: content.leadingAnchor, constant: 16),
            layout.trailingAnchor.constraint(equalTo: content.trailingAnchor, constant: -16),
            layout.topAnchor.constraint(equalTo: content.topAnchor, constant: 16),
            layout.bottomAnchor.constraint(lessThanOrEqualTo: content.bottomAnchor, constant: -12),
        ])
    }

    private func divider() -> NSBox {
        let box = NSBox()
        box.boxType = .separator
        return box
    }

    private static func meter(_ label: String) -> NSLevelIndicator {
        let meter = NSLevelIndicator()
        meter.minValue = 0
        meter.maxValue = 1
        meter.levelIndicatorStyle = .continuousCapacity
        meter.setAccessibilityLabel(label)
        return meter
    }

    private func row(_ views: [NSView]) -> NSStackView {
        let list = NSStackView(views: views)
        list.orientation = .horizontal
        list.alignment = .centerY
        list.distribution = .fill
        list.spacing = 9
        views.first?.setContentHuggingPriority(.defaultLow, for: .horizontal)
        return list
    }

    @objc private func reloadDevices() {
        inputs = MixerDevices.physical(kAudioDevicePropertyScopeInput)
        outputs = MixerDevices.physical(kAudioDevicePropertyScopeOutput)
        populate(input, inputs, .input)
        populate(output, outputs, .output)
        updateControls()
        if !MixerDevices.driverReady {
            status.stringValue = driverPackage == nil
                ? "Для системных устройств нужен отдельный драйвер AG Media."
                : "Установи драйвер AG Media и перезагрузи Mac, чтобы появились системные устройства."
        } else if inputs.isEmpty || outputs.isEmpty {
            status.stringValue = "Подключи физический микрофон и наушники или динамики."
        } else {
            status.stringValue = "При запуске AG Media станет системным входом и выходом."
        }
    }

    private func populate(_ popup: NSPopUpButton, _ devices: [MixerDevices.Device], _ kind: MixerDevices.Default) {
        let preferred = popup.selectedItem?.representedObject as? String
            ?? preferences.string(forKey: "mixerDevice.\(kind.rawValue)")
        popup.removeAllItems()
        for device in devices {
            let item = NSMenuItem(title: device.name, action: nil, keyEquivalent: "")
            item.representedObject = device.uid
            popup.menu?.addItem(item)
        }
        if let preferred, let index = devices.firstIndex(where: { $0.uid == preferred }) {
            popup.selectItem(at: index)
        } else if let id = MixerDevices.current(kind), let index = devices.firstIndex(where: { $0.id == id }) {
            popup.selectItem(at: index)
        } else if !devices.isEmpty {
            popup.selectItem(at: 0)
        }
    }

    /// Keep the requested modes fixed during device startup, then allow live changes.
    private func updateControls() {
        let idle = !mixer.running && startup == nil
        incoming.isEnabled = startup == nil
        outgoing.isEnabled = startup == nil
        refresh.isEnabled = idle
        input.isEnabled = idle && !inputs.isEmpty
        output.isEnabled = idle && !outputs.isEmpty
        toggle.isEnabled = mixer.running || (idle && !inputs.isEmpty && !outputs.isEmpty && MixerDevices.driverReady)
        toggle.title = mixer.running ? "Остановить" : "Запустить"
        install.isHidden = driverPackage == nil || MixerDevices.driverReady
        install.isEnabled = idle
    }

    private var driverPackage: URL? {
        Bundle.main.url(forResource: "AGMediaVirtualAudio", withExtension: "pkg")
    }

    @objc private func installDriver() {
        if let driverPackage { NSWorkspace.shared.open(driverPackage) }
    }

    /// Map saved indices from earlier releases to the same realtime filter settings.
    private func cleanup(_ control: NSPopUpButton) -> MixerCleanup {
        MixerCleanup(rawValue: control.indexOfSelectedItem) ?? .off
    }

    /// Show which path is audible, including per-route failures and model fallback.
    private func updateIsolationStatus() {
        latency.isHidden = cleanup(incoming) != .isolation && cleanup(outgoing) != .isolation
        if incomingStatus.stringValue != mixer.incomingStatus { incomingStatus.stringValue = mixer.incomingStatus }
        if outgoingStatus.stringValue != mixer.outgoingStatus { outgoingStatus.stringValue = mixer.outgoingStatus }
    }

    /// Keep each device's setting across route changes and restarts.
    @objc private func changeSuppression() {
        preferences.set(incoming.indexOfSelectedItem, forKey: "mixerLevelIncoming")
        preferences.set(outgoing.indexOfSelectedItem, forKey: "mixerLevelOutgoing")
        mixer.setSuppression(incoming: cleanup(incoming), outgoing: cleanup(outgoing))
        updateIsolationStatus()
    }

    @objc private func toggleRouting() {
        if mixer.running {
            end("Маршрутизация остановлена. Системные устройства восстановлены.")
            return
        }
        guard startup == nil, inputs.indices.contains(input.indexOfSelectedItem),
              outputs.indices.contains(output.indexOfSelectedItem) else { return }
        let mic = inputs[input.indexOfSelectedItem]
        let headphones = outputs[output.indexOfSelectedItem]
        status.stringValue = "Подключаю аудиоустройства…"
        startup = Task { [weak self] in
            guard let self else { return }
            defer {
                self.startup = nil
                self.updateControls()
            }
            do {
                try await self.mixer.start(mic: mic, headphones: headphones,
                                           suppressIncoming: self.cleanup(self.incoming),
                                           suppressOutgoing: self.cleanup(self.outgoing))
                self.preferences.set(mic.uid, forKey: "mixerDevice.input")
                self.preferences.set(headphones.uid, forKey: "mixerDevice.output")
                self.changeSuppression()
                self.status.stringValue = "Микшер работает · \(mic.name) / \(headphones.name)"
                self.timer = Timer.scheduledTimer(withTimeInterval: 0.15, repeats: true) { [weak self] _ in
                    MainActor.assumeIsolated { self?.updateMeters() }
                }
            } catch is CancellationError {
                return
            } catch {
                self.status.stringValue = error.localizedDescription
            }
        }
        updateControls()
    }

    /// Poll the actual audio meters and recover when a selected endpoint is detached.
    private func updateMeters() {
        guard mixer.running else { return }
        updateIsolationStatus()
        systemLevel.floatValue = mixer.incomingLevel
        micLevel.floatValue = mixer.outgoingLevel
        let now = ProcessInfo.processInfo.systemUptime
        if now >= nextDeviceCheck {
            nextDeviceCheck = now + 1
            if !mixer.devicesStillMatch() { end("Аудиоустройство отключилось или изменило формат. Выбери устройство и запусти снова.") }
        }
    }

    private func end(_ message: String) {
        timer?.invalidate()
        timer = nil
        let restored = mixer.stop()
        updateIsolationStatus()
        systemLevel.floatValue = 0
        micLevel.floatValue = 0
        reloadDevices()
        status.stringValue = restored ? message : VirtualAudioMixer.Failure.restoreDefaults.localizedDescription
    }
}
