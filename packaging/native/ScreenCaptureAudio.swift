import AVFoundation
import Foundation

enum CaptureSource: String, Codable, CaseIterable {
    case system, microphone
}

/// On-disk work item. The recorder keeps one reusable PCM window per source.
struct CaptureChunk {
    let source: CaptureSource
    let startMs: Int
    let url: URL

    var id: String { url.lastPathComponent }

    init(source: CaptureSource, startMs: Int, folder: URL) {
        self.source = source
        self.startMs = startMs
        url = folder.appendingPathComponent("\(source.rawValue)-\(startMs).wav")
    }

    init?(url: URL) {
        let parts = url.deletingPathExtension().lastPathComponent.split(separator: "-")
        guard url.pathExtension == "wav", parts.count == 2,
              let source = CaptureSource(rawValue: String(parts[0])),
              let start = Int(parts[1]), (0..<CaptureSession.maximumMs).contains(start),
              (try? url.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey])).map({
                  $0.isRegularFile == true && $0.isSymbolicLink != true
              }) == true else { return nil }
        self.source = source
        self.startMs = start
        self.url = url
    }
}

/// Convert each native PCM source to timestamped 16 kHz WAV windows for the local recognizer.
final class CaptureAudioWindows {
    private static let rate: UInt32 = 16_000
    private static let window = Int(rate) * 4
    private let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: Double(rate),
                                       channels: 1, interleaved: false)!
    private let source: CaptureSource
    private let folder: URL
    private let deliver: (CaptureChunk) -> Void
    private var converter: AVAudioConverter?
    private var input: AVAudioPCMBuffer?
    private var output: AVAudioPCMBuffer?
    private var pcm = [Int16](repeating: 0, count: window)
    private var count = 0
    private var startSample = 0

    init(source: CaptureSource, folder: URL, deliver: @escaping (CaptureChunk) -> Void) {
        self.source = source
        self.folder = folder
        self.deliver = deliver
    }

    /// Convert into buffers owned by this capture queue and return a peak for the live meter.
    func append(_ sample: CMSampleBuffer, relative: CMTime) throws -> Double {
        let frames = sample.numSamples
        guard frames > 0, frames <= 192_000, let description = sample.formatDescription else {
            throw CaptureFailure.audioFormat
        }
        let sourceFormat = AVAudioFormat(cmAudioFormatDescription: description)
        guard (8_000...192_000).contains(sourceFormat.sampleRate) else { throw CaptureFailure.audioFormat }
        let outputFrames = AVAudioFrameCount(ceil(Double(frames) * format.sampleRate / sourceFormat.sampleRate) + 64)
        let changed = converter?.inputFormat != sourceFormat
        if changed {
            try flush()
            converter = AVAudioConverter(from: sourceFormat, to: format)
            converter?.primeMethod = .none
        }
        if changed || (input?.frameCapacity ?? 0) < frames {
            input = AVAudioPCMBuffer(pcmFormat: sourceFormat, frameCapacity: AVAudioFrameCount(frames))
        }
        if (output?.frameCapacity ?? 0) < outputFrames {
            output = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: outputFrames)
        }
        guard let input, let output, let converter else { throw CaptureFailure.audioFormat }
        input.frameLength = AVAudioFrameCount(frames)
        output.frameLength = 0
        guard CMSampleBufferCopyPCMDataIntoAudioBufferList(sample, at: 0, frameCount: Int32(frames),
                                                           into: input.mutableAudioBufferList) == noErr else {
            throw CaptureFailure.audioFormat
        }
        var supplied = false
        var error: NSError?
        let converted = converter.convert(to: output, error: &error) { _, status in
            status.pointee = supplied ? .noDataNow : .haveData
            if supplied { return nil }
            supplied = true
            return input
        }
        guard converted != .error, let samples = output.floatChannelData?[0] else {
            throw error ?? CaptureFailure.audioFormat as NSError
        }
        let position = Int(CMTimeConvertScale(relative, timescale: Int32(Self.rate), method: .roundHalfAwayFromZero).value)
        return try buffer(samples, length: Int(output.frameLength), position: position)
    }

    /// Start a new window after a capture discontinuity, so missing time never moves later speech.
    private func buffer(_ samples: UnsafePointer<Float>, length: Int, position: Int) throws -> Double {
        if count > 0 && abs(position - startSample - count) > Int(Self.rate) / 8 { try flush() }
        var peak: Float = 0
        for index in 0..<length {
            if count == 0 { startSample = position + index }
            let value = samples[index].isFinite ? min(1, max(-1, samples[index])) : 0
            peak = max(peak, abs(value))
            pcm[count] = Int16((value * 32767).rounded()).littleEndian
            count += 1
            if count == Self.window { try flush() }
        }
        return Double(peak)
    }

    /// Persist one independent, bounded WAV before notifying the transcription consumer.
    func flush() throws {
        guard count > 0 else { return }
        let chunk = CaptureChunk(source: source, startMs: startSample * 1000 / Int(Self.rate), folder: folder)
        let size = UInt32(count * MemoryLayout<Int16>.size)
        var wave = Data(capacity: 44 + Int(size))
        func word(_ number: UInt32) {
            var value = number.littleEndian
            withUnsafeBytes(of: &value) { wave.append(contentsOf: $0) }
        }
        wave.append(contentsOf: "RIFF".utf8)
        word(size + 36)
        wave.append(contentsOf: "WAVEfmt ".utf8)
        for value: UInt32 in [16, 0x00010001, Self.rate, Self.rate * 2, 0x00100002] { word(value) }
        wave.append(contentsOf: "data".utf8)
        word(size)
        pcm.withUnsafeBytes { wave.append(contentsOf: $0.prefix(Int(size))) }
        try wave.write(to: chunk.url, options: .atomic)
        count = 0
        deliver(chunk)
    }
}
