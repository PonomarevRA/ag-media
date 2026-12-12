import Foundation

@main
struct CaptureSpeechTest {
    /// Cover mixed sources, near echoes, identical repeats, split annotations and saved session paths.
    static func main() throws {
        func cue(_ start: Int, _ text: String, _ source: String = "system") -> CaptureCue {
            CaptureCue(startMs: start, endMs: start + 850, text: text, source: source)
        }
        let raw = [cue(0, "(upbeat"), cue(200, "music)"), cue(500, "[ШУМ]"), cue(900, "OCR", "screen"),
                   cue(1000, "Привет!"), cue(1146, "привет", "microphone"), cue(1150, "Другое", "microphone"),
                   cue(2000, "музыка"), cue(2060, "музыка"), cue(3100, "привет", "microphone")]
        let visible = CaptureSpeech.visible(raw)
        precondition(visible.map(\.text) == ["Привет!", "Другое", "музыка", "музыка", "привет"])
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        var session = try CaptureSession(root: root, language: "ru", sources: [.system], target: "Окно Safari")
        try Data().write(to: session.media)
        session.transcript.segments = [cue(0, "[Music]"), cue(1000, "Начало:/\n" + String(repeating: "я", count: 100))]
        try session.save()
        try session.finishName()
        let name = session.folder.lastPathComponent
        precondition(name.contains("Окно Safari — Начало я") && !name.contains(":") && name.utf8.count < 255)
        let reopened = try CaptureSession(root: root, selected: session.folder)
        precondition(reopened.transcript.session == session.transcript.session)
        let old = root.appendingPathComponent(session.transcript.session)
        try FileManager.default.moveItem(at: session.folder, to: old)
        _ = try CaptureSession(root: root, selected: old)
        print("PASS speech filter and readable + legacy session names")
        if let file = CommandLine.arguments.dropFirst().first {
            let data = try Data(contentsOf: URL(fileURLWithPath: file))
            let transcript = try JSONDecoder().decode(CaptureTranscript.self, from: data)
            let speech = transcript.timeline.filter(CaptureSpeech.isSpeech)
            let filtered = CaptureSpeech.visible(transcript.timeline)
            print("raw", transcript.timeline.count, "speech", speech.count, "visible", filtered.count,
                  "ms", filtered.map(\.startMs))
        }
    }
}
