import AVFoundation

/// Keep the video and the independent audio sources on their original timeline.
@available(macOS 15, *)
enum CapturePlayback {
    /// Combine the original picture with only the cleaned tracks. Never play both copies.
    @MainActor
    static func item(for session: CaptureSession, cleaned: Bool) async throws -> AVPlayerItem {
        guard cleaned else { return AVPlayerItem(url: session.media) }
        let composition = AVMutableComposition()
        if !session.isAudioOnly {
            let video = AVURLAsset(url: session.media)
            guard let picture = try await video.loadTracks(withMediaType: .video).first else {
                throw CaptureFailure.videoFormat
            }
            try await insert(picture, into: composition)
        }
        let clean = AVURLAsset(url: session.cleanAudio)
        let tracks = try await clean.loadTracks(withMediaType: .audio)
        guard !tracks.isEmpty, tracks.count == session.transcript.sources.count else {
            throw CaptureFailure.audioFormat
        }
        for track in tracks {
            try await insert(track, into: composition)
        }
        return AVPlayerItem(asset: composition)
    }

    /// Respect differing start timestamps for the screen, system audio and microphone.
    private static func insert(_ track: AVAssetTrack, into composition: AVMutableComposition) async throws {
        let span = try await track.load(.timeRange)
        try Task.checkCancellation()
        guard span.isValid, span.duration > .zero,
              let target = composition.addMutableTrack(withMediaType: track.mediaType,
                                                        preferredTrackID: kCMPersistentTrackID_Invalid) else {
            throw CaptureFailure.empty
        }
        try target.insertTimeRange(span, of: track, at: span.start)
    }
}
