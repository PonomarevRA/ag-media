import Foundation

struct CaptureCue: Codable {
    let startMs: Int
    let endMs: Int?
    let text: String
    let source: String?
    var speaker: Int?
    var overlap: Bool?
}

struct CaptureSpeechWindow: Decodable {
    let segments: [CaptureCue]
    let speakerWarning: String?
    var isolation: String?
}

struct CaptureTranscript: Codable {
    var version = 1
    let session: String
    let language: String
    let sources: [CaptureSource]
    var audioOnly: Bool?
    var model: String?
    var cleanup: Int?
    var folderPrefix: String?
    var segments: [CaptureCue] = []
    var screenUpdates: [CaptureCue]?
    var processed: Set<String> = []
    var complete = false
    var losses: [String: Int] = [:]

    /// Keep compatibility with recordings made before live OCR.
    var timeline: [CaptureCue] {
        (segments + (screenUpdates ?? [])).sorted { ($0.startMs, $0.source ?? "") < ($1.startMs, $1.source ?? "") }
    }
}

struct CaptureReview: Decodable {
    let rows: [CaptureCue]
    let visualStatus: String
}

struct CaptureSession {
    static let maximumSeconds = 2 * 60 * 60
    static let maximumMs = maximumSeconds * 1000

    private(set) var folder: URL
    var transcript: CaptureTranscript

    var cleanAudio: URL { folder.appendingPathComponent("clean.m4a") }
    var video: URL { folder.appendingPathComponent("screen.mov") }
    var isAudioOnly: Bool { transcript.audioOnly == true }
    var media: URL { isAudioOnly ? folder.appendingPathComponent("audio.mov") : video }
    var text: URL { folder.appendingPathComponent("transcript.json") }
    var chunkFolder: URL { folder.appendingPathComponent(".audio-pending", isDirectory: true) }

    /// Start in a private, unique directory within the active Studio workspace.
    init(root: URL, language: String, sources: [CaptureSource], audioOnly: Bool = false,
         target: String = "Экран", model: String = "auto", cleanup: Int = 0) throws {
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true,
                                                attributes: [.posixPermissions: 0o700])
        guard try Self.localDirectory(root) else { throw CaptureFailure.storage }
        let identity = UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased()
        let date = DateFormatter()
        date.locale = Locale(identifier: "en_US_POSIX")
        date.dateFormat = "yyyy-MM-dd HH.mm.ss"
        let prefix = date.string(from: Date()) + " — " + CaptureSpeech.snippet(target)
        folder = root.appendingPathComponent(prefix + " [" + identity + "]", isDirectory: true)
        transcript = CaptureTranscript(session: identity, language: language, sources: sources,
                                       audioOnly: audioOnly ? true : nil, model: model, cleanup: cleanup, folderPrefix: prefix)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false,
                                                attributes: [.posixPermissions: 0o700])
        try FileManager.default.createDirectory(at: chunkFolder, withIntermediateDirectories: false,
                                                attributes: [.posixPermissions: 0o700])
        try save()
    }

    /// Reopen an existing pair without reading arbitrary directories selected in the file picker.
    init(root: URL, selected: URL) throws {
        let directory = selected.standardizedFileURL
        guard directory.deletingLastPathComponent().path == root.standardizedFileURL.path,
              try Self.localDirectory(root), try Self.localDirectory(directory) else { throw CaptureFailure.storage }
        let text = directory.appendingPathComponent("transcript.json")
        let fileInfo = try text.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey])
        guard fileInfo.isRegularFile == true, fileInfo.isSymbolicLink != true,
              (fileInfo.fileSize ?? Int.max) <= 32 * 1024 * 1024 else { throw CaptureFailure.storage }
        let transcript = try JSONDecoder().decode(CaptureTranscript.self, from: Data(contentsOf: text))
        let name = directory.lastPathComponent
        guard transcript.version == 1, transcript.session.range(of: "^[0-9a-f]{32}$", options: .regularExpression) != nil,
              name == transcript.session || name.hasSuffix(" [" + transcript.session + "]") else { throw CaptureFailure.storage }
        folder = directory
        self.transcript = transcript
        let mediaInfo = try media.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey])
        guard mediaInfo.isRegularFile == true, mediaInfo.isSymbolicLink != true else { throw CaptureFailure.storage }
    }

    /// Move only after the writer and all pending recognition tasks have released their URLs.
    mutating func finishName() throws {
        guard let prefix = transcript.folderPrefix,
              folder.lastPathComponent == prefix + " [" + transcript.session + "]",
              let first = transcript.segments.first(where: CaptureSpeech.isSpeech) else { return }
        let words = CaptureSpeech.snippet(first.text)
        guard !words.isEmpty else { return }
        let name = prefix + " — " + words + " [" + transcript.session + "]"
        let destination = folder.deletingLastPathComponent().appendingPathComponent(name, isDirectory: true)
        try FileManager.default.moveItem(at: folder, to: destination)
        folder = destination
    }

    /// Write the manifest atomically before reclaiming any successfully recognized WAVs.
    func save() throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .prettyPrinted, .withoutEscapingSlashes]
        try encoder.encode(transcript).write(to: text, options: .atomic)
    }

    func pending() throws -> [CaptureChunk] {
        guard FileManager.default.fileExists(atPath: chunkFolder.path) else { return [] }
        guard try Self.localDirectory(chunkFolder) else { throw CaptureFailure.storage }
        let files = try FileManager.default.contentsOfDirectory(at: chunkFolder,
                                                                includingPropertiesForKeys: [.isRegularFileKey, .isSymbolicLinkKey])
        return files.compactMap(CaptureChunk.init(url:))
            .filter { !transcript.processed.contains($0.id) }
            .sorted { ($0.startMs, $0.source.rawValue) < ($1.startMs, $1.source.rawValue) }
    }

    private static func localDirectory(_ url: URL) throws -> Bool {
        let metadata = try url.resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey])
        return metadata.isDirectory == true && metadata.isSymbolicLink != true
    }
}

struct CaptureRequestError: LocalizedError {
    let message: String
    var errorDescription: String? { message }
}

private struct CaptureServiceError: Decodable { let error: String }

/// Send only bounded audio windows and saved session identifiers to the owned loopback service.
final class ScreenCaptureClient {
    private let origin: URL
    private let token: String
    private let transport: URLSession

    init(origin: URL, token: String) {
        self.origin = origin
        self.token = token
        let settings = URLSessionConfiguration.ephemeral
        settings.timeoutIntervalForResource = 7200
        transport = URLSession(configuration: settings)
    }

    /// Convert local ASR segments into tagged playback cues on the capture clock.
    func recognize(_ chunk: CaptureChunk, language: String, diarizeSession: String?,
                   speakerFloor: Int = 0, model: String = "auto", cleanup: Int = 0) async throws -> CaptureSpeechWindow {
        var query = [
            URLQueryItem(name: "model", value: model), URLQueryItem(name: "cleanup", value: String(cleanup)),
            URLQueryItem(name: "lang", value: language), URLQueryItem(name: "start_ms", value: String(chunk.startMs))
        ]
        if let diarizeSession {
            query.append(contentsOf: [
                URLQueryItem(name: "diarize", value: "1"), URLQueryItem(name: "session", value: diarizeSession),
                URLQueryItem(name: "source", value: chunk.source.rawValue),
                URLQueryItem(name: "speaker_floor", value: String(speakerFloor))
            ])
        }
        var request = request("desktop-capture-audio", timeout: cleanup == 4 ? 60 : 40, query: query)
        request.setValue("audio/wav", forHTTPHeaderField: "Content-Type")
        let (data, response) = try await transport.upload(for: request, fromFile: chunk.url)
        let reply: CaptureSpeechWindow = try decode(data, response: response)
        let cues = reply.segments.map { CaptureCue(startMs: $0.startMs, endMs: $0.endMs, text: $0.text,
                                                    source: chunk.source.rawValue, speaker: $0.speaker, overlap: $0.overlap) }
        return CaptureSpeechWindow(segments: cues, speakerWarning: reply.speakerWarning, isolation: reply.isolation)
    }

    /// Only an opaque ID crosses the authenticated local channel.
    func cleanAudio(_ identity: String) async throws -> Bool {
        var request = request("desktop-capture-clean", timeout: 7200)
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONEncoder().encode(["session": identity])
        let (data, response) = try await transport.data(for: request)
        let result: [String: Bool] = try decode(data, response: response)
        guard result["saved"] == true else { throw CaptureFailure.response }
        return result["fallback"] == true
    }

    func analyze(_ identity: String) async throws -> CaptureReview {
        var request = request("desktop-capture-analyze", timeout: 1800)
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONEncoder().encode(["session": identity])
        let (data, response) = try await transport.data(for: request)
        return try decode(data, response: response)
    }

    private func request(_ route: String, timeout: TimeInterval, query: [URLQueryItem] = []) -> URLRequest {
        var components = URLComponents(url: origin.appendingPathComponent("api/\(route)"), resolvingAgainstBaseURL: false)!
        if !query.isEmpty { components.queryItems = query }
        var request = URLRequest(url: components.url!, timeoutInterval: timeout)
        request.httpMethod = "POST"
        request.setValue(origin.absoluteString, forHTTPHeaderField: "Origin")
        request.setValue("1", forHTTPHeaderField: "X-Voice-Studio")
        request.setValue(token, forHTTPHeaderField: "X-Voice-Capture-Token")
        return request
    }

    private func decode<T: Decodable>(_ data: Data, response: URLResponse) throws -> T {
        guard let response = response as? HTTPURLResponse else { throw CaptureFailure.response }
        guard response.statusCode == 200 else {
            throw CaptureRequestError(message: (try? JSONDecoder().decode(CaptureServiceError.self, from: data).error)
                                      ?? CaptureFailure.response.localizedDescription)
        }
        return try JSONDecoder().decode(T.self, from: data)
    }
}
