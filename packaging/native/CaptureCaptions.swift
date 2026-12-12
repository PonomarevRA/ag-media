import AppKit

/// Three live utterances share a single adjustable background, leaving text opaque.
@MainActor
final class CaptureCaptions {
    let view = NSStackView()
    let controls = NSStackView()
    let stop = NSButton()
    let expand = NSButton()
    private let lines = (0..<3).map { _ in NSTextField(wrappingLabelWithString: "") }
    private let opacity = NSSlider()
    private weak var panel: NSWindow?
    private var captionWidth: NSLayoutConstraint?

    /// Assemble the subtitle region once so partial transcripts do not resize the window.
    func configure(_ panel: NSWindow) {
        self.panel = panel
        view.orientation = .vertical
        view.alignment = .width
        view.spacing = 4
        view.isHidden = true
        for (index, line) in lines.enumerated() {
            line.maximumNumberOfLines = index == 2 ? 3 : 1
            line.lineBreakMode = index == 2 ? .byWordWrapping : .byTruncatingTail
            line.font = .systemFont(ofSize: index == 2 ? 17 : 13, weight: index == 2 ? .semibold : .regular)
            line.textColor = .white.withAlphaComponent([0.68, 0.84, 1][index])
            line.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
            line.setContentCompressionResistancePriority(.defaultLow, for: .vertical)
            line.setContentHuggingPriority(.defaultLow, for: .vertical)
            view.addArrangedSubview(line)
            line.widthAnchor.constraint(equalTo: view.widthAnchor).isActive = true
        }
        let label = NSTextField(labelWithString: "Прозрачность")
        label.font = .systemFont(ofSize: 11)
        label.textColor = .white
        opacity.minValue = 0
        opacity.maxValue = 75
        opacity.doubleValue = UserDefaults.standard.object(forKey: "captureTransparency") as? Double ?? 20
        opacity.target = self
        opacity.action = #selector(changeTransparency)
        opacity.isContinuous = true
        opacity.controlSize = .small
        opacity.setAccessibilityLabel("Прозрачность фона субтитров")
        stop.title = ""
        stop.isBordered = false
        stop.image = NSImage(systemSymbolName: "stop.circle.fill", accessibilityDescription: "Остановить запись")
        stop.contentTintColor = .systemRed
        stop.toolTip = "Остановить запись"
        stop.setAccessibilityLabel("Остановить запись")
        stop.isHidden = true
        controls.isHidden = true
        controls.alignment = .centerY
        controls.spacing = 8
        controls.addArrangedSubview(label)
        controls.addArrangedSubview(opacity)
        expand.title = ""
        expand.isBordered = false
        expand.image = NSImage(systemSymbolName: "arrow.up.left.and.arrow.down.right", accessibilityDescription: "Развернуть панель")
        expand.toolTip = "Развернуть панель"
        expand.setAccessibilityLabel("Развернуть панель")
        expand.isHidden = true
        controls.addArrangedSubview(expand)
        controls.addArrangedSubview(stop)
        controls.setContentHuggingPriority(.required, for: .vertical)
        controls.heightAnchor.constraint(equalToConstant: 22).isActive = true
    }

    /// Keep close, stop and expand controls legible at every allowed background alpha.
    func show(_ visible: Bool) {
        // Hidden AppKit stack items can be detached. Constrain width only while attached.
        captionWidth?.isActive = false
        view.isHidden = !visible
        controls.isHidden = !visible
        if visible, let content = panel?.contentView {
            captionWidth = view.widthAnchor.constraint(equalTo: content.widthAnchor, constant: -24)
            captionWidth?.isActive = true
        }
        panel?.isOpaque = !visible
        panel?.contentView?.appearance = visible ? NSAppearance(named: .darkAqua) : nil
        if visible { changeTransparency() }
        else { panel?.backgroundColor = .windowBackgroundColor }
    }

    @objc private func changeTransparency() {
        let value = opacity.doubleValue
        UserDefaults.standard.set(value, forKey: "captureTransparency")
        panel?.backgroundColor = NSColor(white: 0.06, alpha: 1 - value / 100)
        opacity.toolTip = "\(Int(value)) %"
    }

    /// OCR remains in the full timeline and cannot displace the active speaker.
    func display(_ cues: [CaptureCue]) {
        let recent = cues.reversed().lazy.filter { $0.source == "microphone" || $0.source == "system" }.prefix(3)
        for label in lines {
            label.stringValue = ""
            label.toolTip = nil
        }
        if recent.isEmpty { lines[2].stringValue = "Здесь появятся субтитры" }
        for (label, cue) in zip(lines.reversed(), recent) {
            let source = cue.source == "microphone" ? "Микрофон" : "Система"
            var name = cue.speaker.map { "Голос \($0)" } ?? source
            if cue.overlap == true { name = "Несколько голосов" }
            label.stringValue = name + "  " + cue.text
            label.toolTip = name == source ? label.stringValue : source + " · " + label.stringValue
        }
    }
}

/// Sum allocated space in the recording workspace without following links to other folders.
enum CaptureStorage {
    static func bytes(in root: URL) -> Int64? {
        let fm = FileManager.default
        if !fm.fileExists(atPath: root.path) { return 0 }
        let keys: Set<URLResourceKey> = [.isSymbolicLinkKey, .isRegularFileKey, .totalFileAllocatedSizeKey, .fileSizeKey]
        guard (try? root.resourceValues(forKeys: keys))?.isSymbolicLink == false,
              let files = fm.enumerator(at: root, includingPropertiesForKeys: Array(keys)) else { return nil }
        var bytes: Int64 = 0
        for case let file as URL in files {
            guard let info = try? file.resourceValues(forKeys: keys), info.isSymbolicLink != true,
                  info.isRegularFile == true else { continue }
            bytes += Int64(info.totalFileAllocatedSize ?? info.fileSize ?? 0)
        }
        return bytes
    }
}
