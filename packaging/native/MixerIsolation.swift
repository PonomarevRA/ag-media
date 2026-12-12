import Foundation

/// A route's saved menu index is independent of the four realtime DSP strengths.
enum MixerCleanup: Int, CaseIterable {
    case off, soft, medium, strong, isolation

    var title: String {
        switch self {
        case .off: "Шум · Выкл."
        case .soft: "Шум · Мягко"
        case .medium: "Шум · Средне"
        case .strong: "Шум · Сильно"
        case .isolation: "Изоляция голоса"
        }
    }

    var strength: Float {
        switch self {
        case .off, .isolation: 0
        case .soft: 0.35
        case .medium: 0.7
        case .strong: 1
        }
    }
}

/// Keep microphone samples and the process token on the authenticated Studio connection.
private final class MixerLocalOnly: NSObject, URLSessionTaskDelegate {
    /// Never follow a redirect with the audio body or credentials.
    func urlSession(_ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
                    newRequest request: URLRequest, completionHandler: @escaping (URLRequest?) -> Void) {
        completionHandler(nil)
    }
}

/// Serialize each route's ring access with main-actor mode changes and route destruction.
/// Each suspended request owns exactly one second of PCM. The HAL never waits for networking.
@MainActor
final class MixerIsolation {
    private static let samples = 16_000
    private let origin: URL
    private let token: String
    private let transport: URLSession
    private var worker: Task<Void, Never>?
    private(set) var status = ""

    /// Use a separate ephemeral transport per direction so both can process audio concurrently.
    init(origin: URL, token: String, configuration: URLSessionConfiguration = .ephemeral) {
        self.origin = origin
        self.token = token
        transport = URLSession(configuration: configuration, delegate: MixerLocalOnly(), delegateQueue: nil)
    }

    deinit { transport.invalidateAndCancel() }

    /// The reference comes from the headphones sink, including its own isolation delay.
    func configure(_ route: OpaquePointer, mode: MixerCleanup, reference: OpaquePointer? = nil) {
        AGMixerSetSuppression(route, mode.strength)
        let enabled = mode == .isolation
        guard enabled != (worker != nil) else { return }
        stop()
        AGMixerSetIsolation(route, enabled)
        guard enabled else { return }
        if let reference { _ = AGMixerReadReference(reference, nil, 0) }
        status = "Буферизация…"
        worker = Task { [weak self] in
            await self?.process(route, reference: reference)
        }
    }

    /// Cancellation is also a generation fence. A replaced task cannot write to a reopened route.
    func stop() {
        worker?.cancel()
        worker = nil
        status = ""
    }

    /// Wait for both clocks with bounded tolerance. Skip the optional reference if its sink stalls.
    private func process(_ route: OpaquePointer, reference: OpaquePointer?) async {
        var input = [Int16](repeating: 0, count: Self.samples)
        var playback = [Int16](repeating: 0, count: reference == nil ? 0 : Self.samples)
        while !Task.isCancelled {
            var count = 0, played = 0, waits = 0
            while !Task.isCancelled {
                if count < input.count {
                    count += read(route, into: &input, offset: count, isReference: false)
                }
                if let reference, played < playback.count {
                    played += read(reference, into: &playback, offset: played, isReference: true)
                }
                if count == input.count {
                    if played == playback.count { break }
                    if waits == 3 {
                        _ = AGMixerReadReference(reference, nil, 0)
                        break
                    }
                    waits += 1
                }
                try? await Task.sleep(for: .milliseconds(20))
            }
            guard !Task.isCancelled else { return }
            let paired = played == Self.samples
            var body = input.withUnsafeBytes { Data($0) }
            if paired { playback.withUnsafeBytes { body.append(contentsOf: $0) } }
            do {
                let (data, mode) = try await isolate(body, microphone: reference != nil, paired: paired)
                guard !Task.isCancelled else { return }
                status = mode
                input.withUnsafeMutableBytes { _ = data.copyBytes(to: $0) }
                await write(input, to: route)
            } catch {
                guard !Task.isCancelled else { return }
                // The bridge outputs silence on underrun. Never copy the unprocessed request to the sink.
                status = "Ошибка · тишина до повтора"
            }
        }
    }

    /// Read at most the space remaining in this window. A freshly switched route can return zero.
    private func read(_ route: OpaquePointer, into samples: inout [Int16], offset: Int, isReference: Bool) -> Int {
        samples.withUnsafeMutableBufferPointer { buffer in
            let dst = buffer.baseAddress! + offset
            let free = UInt32(buffer.count - offset)
            return Int(isReference ? AGMixerReadReference(route, dst, free) : AGMixerReadIsolation(route, dst, free))
        }
    }

    /// Retain the unwritten suffix when the playback queue is temporarily full.
    private func write(_ samples: [Int16], to route: OpaquePointer) async {
        var offset = 0
        while !Task.isCancelled && offset < samples.count {
            let accepted = samples.withUnsafeBufferPointer { buffer in
                AGMixerWriteIsolation(route, buffer.baseAddress! + offset, UInt32(buffer.count - offset))
            }
            offset += Int(accepted)
            if offset < samples.count { try? await Task.sleep(for: .milliseconds(20)) }
        }
    }

    /// Only a complete, explicitly classified PCM response can reach the virtual device.
    private func isolate(_ body: Data, microphone: Bool, paired: Bool) async throws -> (Data, String) {
        var query = [URLQueryItem(name: "source", value: microphone ? "microphone" : "system")]
        if paired { query.append(URLQueryItem(name: "reference", value: "1")) }
        let url = origin.appendingPathComponent("api/desktop-mixer-isolate").appending(queryItems: query)
        var request = URLRequest(url: url, timeoutInterval: 12)
        request.httpMethod = "POST"
        request.setValue(origin.absoluteString, forHTTPHeaderField: "Origin")
        request.setValue("1", forHTTPHeaderField: "X-Voice-Studio")
        request.setValue(token, forHTTPHeaderField: "X-Voice-Capture-Token")
        request.setValue("application/octet-stream", forHTTPHeaderField: "Content-Type")
        request.httpBody = body
        let (data, reply) = try await transport.data(for: request)
        guard let response = reply as? HTTPURLResponse, response.statusCode == 200,
              response.mimeType == "application/octet-stream", data.count == Self.samples * MemoryLayout<Int16>.size else {
            throw URLError(.badServerResponse)
        }
        switch response.value(forHTTPHeaderField: "X-Voice-Isolation") {
        case "mrx": return (data, "MRX · выделение речи")
        case "strong": return (data, "Сильная очистка")
        case "unavailable": return (data, "Модель недоступна · сильная очистка")
        default: throw URLError(.badServerResponse)
        }
    }
}
