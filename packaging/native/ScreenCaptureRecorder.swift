import AVFoundation
import CoreImage
import ScreenCaptureKit

enum CaptureFailure: LocalizedError {
    case display, privacy, microphone, audioFormat, videoFormat, empty, interrupted, duration, storage, response

    var errorDescription: String? {
        switch self {
        case .display: return "Не удалось открыть текущий дисплей."
        case .privacy: return "Нет доступа к экрану. Используй «Выбор macOS» или заново добавь текущую Studio в настройки записи экрана."
        case .microphone: return "Разреши доступ к микрофону в настройках macOS или выключи его для этой записи."
        case .audioFormat: return "Не удалось обработать формат звуковой дорожки."
        case .videoFormat: return "Не удалось записать видеодорожку."
        case .empty: return "Запись не получила медиа."
        case .interrupted: return "Захват прерван macOS."
        case .duration: return "Достигнута максимальная длительность записи (2 часа)."
        case .storage: return "Не удалось открыть локальную папку записи."
        case .response: return "Studio не вернула результат анализа."
        }
    }
}

struct CaptureMeter {
    let source: CaptureSource
    let peak: Double
}

/// Own the writer and both audio buffers on the ScreenCaptureKit sample queue.
@available(macOS 15, *)
final class ScreenCaptureRecorder: NSObject, SCStreamOutput, SCStreamDelegate,
    AVCaptureAudioDataOutputSampleBufferDelegate, @unchecked Sendable {
    private let queue = DispatchQueue(label: "ag-media-studio.screen-samples", qos: .userInitiated)
    private let destination: URL
    private let withScreen: Bool
    private let onPreview: ((CGImage, Int) -> Void)?
    private let onMeter: (CaptureMeter) -> Void
    private let onFailure: (Error) -> Void
    private let screenOCR: ScreenOCRStream?
    private let panelMask: CapturePanelMask?
    private let previewContext = CIContext(options: [.cacheIntermediates: false])
    private let previewSlot = DispatchSemaphore(value: 1)
    private var stream: SCStream?
    private var microphoneSession: AVCaptureSession?
    private var microphoneError: NSObjectProtocol?
    private var writer: AVAssetWriter?
    private var videoInput: AVAssetWriterInput?
    private var audioInputs: [CaptureSource: AVAssetWriterInput] = [:]
    private var audioWindows: [CaptureSource: CaptureAudioWindows] = [:]
    private var epoch: CMTime?
    private var hostEpoch: CMTime?
    private var lastFrame: CMSampleBuffer?
    private var lastPreviewMs = -250
    private var lastMeterMs: [CaptureSource: Int] = [:]
    private var meterPeaks: [CaptureSource: Double] = [:]
    private var dropped: [String: Int] = [:]
    private var fatalError: Error?
    private var closing = false

    init(destination: URL, system: Bool, microphone: Bool, chunkFolder: URL,
         withScreen: Bool = true,
         screenOCR: ScreenOCRStream? = nil, panelMask: CapturePanelMask? = nil,
         preview: ((CGImage, Int) -> Void)?, meter: @escaping (CaptureMeter) -> Void,
         chunk: @escaping (CaptureChunk) -> Void, failure: @escaping (Error) -> Void) {
        self.destination = destination
        self.withScreen = withScreen
        onPreview = preview
        onMeter = meter
        onFailure = failure
        self.screenOCR = withScreen ? screenOCR : nil
        self.panelMask = withScreen ? panelMask : nil
        super.init()
        for (source, enabled) in [(CaptureSource.system, system), (.microphone, microphone)] where enabled {
            audioWindows[source] = CaptureAudioWindows(source: source, folder: chunkFolder, deliver: chunk)
        }
    }

    /// Picker consent must stay attached to the original filter. Never broaden it to a display.
    enum Target {
        case microphone
        case currentDisplay(CGDirectDisplayID, panelID: Int?)
        case shared(SCContentFilter)
    }

    /// Request persistent display access only for the explicit current-display shortcut.
    @MainActor
    private func currentDisplay(_ id: CGDirectDisplayID, excluding panelID: Int?) async throws -> SCContentFilter {
        let content: SCShareableContent
        do {
            content = try await DirectDisplayAccess.sources()
        } catch where DirectDisplayAccess.denied(error) {
            throw CaptureFailure.privacy
        }
        guard let display = content.displays.first(where: { $0.displayID == id }) else { throw CaptureFailure.display }
        guard let panelID else { return SCContentFilter(display: display, excludingWindows: []) }
        guard let filtered = CapturePanelPolicy.excludingPanel(panelID, on: display, windows: content.windows) else {
            // An empty exclusion list would silently expose the panel to both the movie and OCR.
            throw CaptureRequestError(message: "Не удалось исключить панель. Открой её снова и повтори запись.")
        }
        return filtered
    }

    /// Start only the chosen inputs. Both capture modes use the same writer and sample clock.
    @MainActor
    func start(target: Target) async throws {
        try Task.checkCancellation()
        if audioWindows[.microphone] != nil {
            guard await AVCaptureDevice.requestAccess(for: .audio) else { throw CaptureFailure.microphone }
        }
        try Task.checkCancellation()
        let filter: SCContentFilter
        switch target {
        case .microphone:
            guard !withScreen, audioWindows[.system] == nil else { throw CaptureFailure.audioFormat }
            try await startMicrophoneOnly()
            return
        case .shared(let selection):
            filter = selection
        case .currentDisplay(let id, let panelID):
            filter = try await currentDisplay(id, excluding: panelID)
        }
        try Task.checkCancellation()
        let configuration = SCStreamConfiguration()
        if withScreen {
            guard let size = CaptureRoute.dimensions(points: filter.contentRect.size,
                                                     scale: CGFloat(filter.pointPixelScale)) else {
                throw CaptureFailure.videoFormat
            }
            configuration.width = size.width
            configuration.height = size.height
            configuration.preservesAspectRatio = true
            configuration.scalesToFit = true
            configuration.minimumFrameInterval = CMTime(value: 1, timescale: 15)
            configuration.queueDepth = screenOCR == nil ? 4 : 6
            configuration.pixelFormat = kCVPixelFormatType_32BGRA
            configuration.showsCursor = true
        }
        configuration.capturesAudio = audioWindows[.system] != nil
        configuration.captureMicrophone = audioWindows[.microphone] != nil
        configuration.sampleRate = 48_000
        configuration.channelCount = 1
        try prepareWriter(width: configuration.width, height: configuration.height)
        let stream = SCStream(filter: filter, configuration: configuration, delegate: self)
        self.stream = stream
        if withScreen { try stream.addStreamOutput(self, type: .screen, sampleHandlerQueue: queue) }
        if configuration.capturesAudio { try stream.addStreamOutput(self, type: .audio, sampleHandlerQueue: queue) }
        if configuration.captureMicrophone { try stream.addStreamOutput(self, type: .microphone, sampleHandlerQueue: queue) }
        try await stream.startCapture()
    }

    /// Open the microphone directly, without requesting display capture permission.
    @MainActor
    private func startMicrophoneOnly() async throws {
        guard audioWindows[.microphone] != nil, let device = AVCaptureDevice.default(for: .audio) else {
            throw CaptureFailure.microphone
        }
        let session = AVCaptureSession()
        let input = try AVCaptureDeviceInput(device: device)
        let output = AVCaptureAudioDataOutput()
        guard session.canAddInput(input) else { throw CaptureFailure.microphone }
        session.addInput(input)
        guard session.canAddOutput(output) else { throw CaptureFailure.microphone }
        session.addOutput(output)
        output.setSampleBufferDelegate(self, queue: queue)
        try prepareWriter(width: 0, height: 0)
        microphoneSession = session
        microphoneError = NotificationCenter.default.addObserver(
            forName: AVCaptureSession.runtimeErrorNotification, object: session, queue: nil
        ) { [weak self] _ in
            guard let self else { return }
            self.queue.async { if !self.closing { self.fail(CaptureFailure.interrupted) } }
        }
        let running = await withCheckedContinuation { continuation in
            queue.async { [self] in
                microphoneSession?.startRunning()
                continuation.resume(returning: microphoneSession?.isRunning == true)
            }
        }
        guard running else { throw CaptureFailure.microphone }
    }

    /// Add independent AAC tracks and a video track only for a screen recording.
    func prepareWriter(width: Int, height: Int) throws {
        guard withScreen || !audioWindows.isEmpty else { throw CaptureFailure.audioFormat }
        let temporary = destination.deletingPathExtension().appendingPathExtension("partial.mov")
        let writer = try AVAssetWriter(outputURL: temporary, fileType: .mov)
        if withScreen {
            let video = AVAssetWriterInput(mediaType: .video, outputSettings: [
                AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: width, AVVideoHeightKey: height
            ])
            video.expectsMediaDataInRealTime = true
            guard writer.canAdd(video) else { throw CaptureFailure.videoFormat }
            writer.add(video)
            videoInput = video
        }
        for source in CaptureSource.allCases where audioWindows[source] != nil {
            let audio = AVAssetWriterInput(mediaType: .audio, outputSettings: [
                AVFormatIDKey: kAudioFormatMPEG4AAC, AVSampleRateKey: 48_000,
                AVNumberOfChannelsKey: 1, AVEncoderBitRateKey: 64_000
            ])
            audio.expectsMediaDataInRealTime = true
            let title = AVMutableMetadataItem()
            title.identifier = .commonIdentifierTitle
            title.value = source.rawValue as NSString
            audio.metadata = [title]
            guard writer.canAdd(audio) else { throw CaptureFailure.audioFormat }
            writer.add(audio)
            audioInputs[source] = audio
        }
        guard writer.startWriting() else { throw writer.error ?? CaptureFailure.videoFormat }
        self.writer = writer
    }

    /// Write samples on their shared capture clock and keep UI preview work bounded.
    func stream(_ stream: SCStream, didOutputSampleBuffer sample: CMSampleBuffer, of type: SCStreamOutputType) {
        ingest(sample, type: type)
    }

    /// Send direct microphone capture through the same timing and audio writer.
    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        ingest(sampleBuffer, type: .microphone)
    }

    func ingest(_ sample: CMSampleBuffer, type: SCStreamOutputType) {
        guard !closing, fatalError == nil, sample.isValid, sample.presentationTimeStamp.isNumeric,
              let writer, writer.status == .writing else { return }
        if type == .screen { receiveVideo(sample, writer: writer) }
        if type == .audio { receiveAudio(sample, source: .system) }
        if type == .microphone { receiveAudio(sample, source: .microphone) }
    }

    /// Only complete, protected samples may reach the writer, held frame, preview and OCR.
    private func receiveVideo(_ original: CMSampleBuffer, writer: AVAssetWriter) {
        guard let videoInput, original.imageBuffer != nil else { return }
        if let attachments = CMSampleBufferGetSampleAttachmentsArray(original, createIfNecessary: false) as? [[SCStreamFrameInfo: Any]],
           let status = attachments.first?[.status] as? Int, status != SCFrameStatus.complete.rawValue { return }
        let sample: CMSampleBuffer
        if let panelMask {
            guard let protected = panelMask.redact(original) else {
                fail(CaptureRequestError(message: "Не удалось исключить панель из видео. Запись остановлена."))
                return
            }
            sample = protected
        } else {
            sample = original
        }
        guard let buffer = sample.imageBuffer else { return }
        if epoch == nil {
            startClock(at: sample.presentationTimeStamp, writer: writer)
        }
        guard let relative = relativeTime(sample) else { return }
        let stamp = milliseconds(relative)
        if stamp >= CaptureSession.maximumMs { fail(CaptureFailure.duration); return }
        if append(sample, to: videoInput, key: "video") {
            lastFrame = sample
            screenOCR?.offer(buffer, at: stamp)
        }
        if let onPreview, stamp - lastPreviewMs >= 250 && previewSlot.wait(timeout: .now()) == .success {
            lastPreviewMs = stamp
            let image = CIImage(cvPixelBuffer: buffer)
            let scale = min(1.0, 720 / image.extent.width)
            let preview = image.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
            guard let frame = previewContext.createCGImage(preview, from: preview.extent.integral) else {
                previewSlot.signal()
                return
            }
            DispatchQueue.main.async { [self] in
                onPreview(frame, stamp)
                previewSlot.signal()
            }
        }
    }

    private func receiveAudio(_ sample: CMSampleBuffer, source: CaptureSource) {
        if !withScreen, epoch == nil, let writer, audioInputs[source] != nil {
            startClock(at: sample.presentationTimeStamp, writer: writer)
        }
        guard let relative = relativeTime(sample), let input = audioInputs[source],
              let windows = audioWindows[source] else { return }
        let stamp = milliseconds(relative)
        guard stamp < CaptureSession.maximumMs else { return }
        append(sample, to: input, key: source.rawValue)
        do {
            let peak = try windows.append(sample, relative: relative)
            meterPeaks[source] = max(meterPeaks[source, default: 0], peak)
            if stamp - lastMeterMs[source, default: -180] >= 180 {
                lastMeterMs[source] = stamp
                let meter = CaptureMeter(source: source, peak: meterPeaks.removeValue(forKey: source) ?? peak)
                DispatchQueue.main.async { [self] in onMeter(meter) }
            }
        } catch {
            fail(error)
        }
    }

    private func startClock(at timestamp: CMTime, writer: AVAssetWriter) {
        epoch = timestamp
        hostEpoch = CMClockGetTime(CMClockGetHostTimeClock())
        writer.startSession(atSourceTime: timestamp)
    }

    private func relativeTime(_ sample: CMSampleBuffer) -> CMTime? {
        guard let epoch else { return nil }
        let time = sample.presentationTimeStamp - epoch
        return time.isNumeric && time >= .zero ? time : nil
    }

    @discardableResult
    private func append(_ sample: CMSampleBuffer, to input: AVAssetWriterInput, key: String) -> Bool {
        if input.isReadyForMoreMediaData && input.append(sample) { return true }
        dropped[key, default: 0] += 1
        if let error = writer?.error { fail(error) }
        return false
    }

    private func fail(_ error: Error) {
        guard fatalError == nil else { return }
        fatalError = error
        DispatchQueue.main.async { [self] in onFailure(error) }
    }

    func stream(_ stream: SCStream, didStopWithError error: Error) {
        queue.async { [self] in if !closing { fail(error) } }
    }

    /// Stop delivering new samples, flush both speech windows and publish only a finalized movie.
    @MainActor
    func stop() async throws -> [String: Int] {
        let stopped = CMClockGetTime(CMClockGetHostTimeClock())
        if let stream { try? await stream.stopCapture() }
        stream = nil
        if let microphoneError { NotificationCenter.default.removeObserver(microphoneError) }
        microphoneError = nil
        // Finalize the movie on its own queue before waiting for a pending Vision read.
        let movie: Result<[String: Int], Error> = await withCheckedContinuation { continuation in
            queue.async { [self] in
                microphoneSession?.stopRunning()
                microphoneSession = nil
                finish(stopped: stopped) { continuation.resume(returning: $0) }
            }
        }
        await screenOCR?.finish()
        return try movie.get()
    }

    private func finish(stopped: CMTime, completion: @escaping (Result<[String: Int], Error>) -> Void) {
        closing = true
        var losses = dropped
        for (source, windows) in audioWindows {
            do { try windows.flush() }
            catch { losses[source.rawValue, default: 0] += 1 }
        }
        guard let writer else { completion(.failure(CaptureFailure.empty)); return }
        guard epoch != nil, writer.status == .writing else {
            let error = writer.error ?? CaptureFailure.empty
            if writer.status == .writing { writer.cancelWriting() }
            completion(.failure(error))
            return
        }
        holdStaticFrame(through: stopped)
        lastFrame = nil
        videoInput?.markAsFinished()
        for input in audioInputs.values { input.markAsFinished() }
        let result = losses
        writer.finishWriting { [destination] in
            do {
                guard writer.status == .completed else { throw writer.error ?? CaptureFailure.videoFormat }
                try FileManager.default.moveItem(at: writer.outputURL, to: destination)
                completion(.success(result))
            } catch {
                completion(.failure(error))
            }
        }
    }

    /// ScreenCaptureKit can go idle for a static desktop; keep its last frame visible through Stop.
    private func holdStaticFrame(through stopped: CMTime) {
        guard let frame = lastFrame, let epoch, let hostEpoch, let videoInput,
              let writer, stopped > hostEpoch else { return }
        let displayInterval = CMTime(value: 1, timescale: 15)
        let limit = CMTime(value: Int64(CaptureSession.maximumSeconds), timescale: 1)
        let end = epoch + min(stopped - hostEpoch, limit)
        let lastPresentation = end - displayInterval
        guard lastPresentation - frame.presentationTimeStamp > displayInterval else { return }
        var timing = CMSampleTimingInfo(duration: displayInterval, presentationTimeStamp: lastPresentation,
                                        decodeTimeStamp: .invalid)
        var result: CMSampleBuffer?
        guard CMSampleBufferCreateCopyWithNewTiming(allocator: kCFAllocatorDefault, sampleBuffer: frame,
                                                     sampleTimingEntryCount: 1, sampleTimingArray: &timing,
                                                     sampleBufferOut: &result) == noErr,
              let result, append(result, to: videoInput, key: "video") else { return }
        writer.endSession(atSourceTime: end)
    }
}

private func milliseconds(_ time: CMTime) -> Int {
    Int(CMTimeConvertScale(time, timescale: 1000, method: .roundTowardZero).value)
}
