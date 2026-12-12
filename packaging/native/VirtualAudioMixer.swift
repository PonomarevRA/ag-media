import AVFoundation
import CoreAudio
import Darwin
import Foundation

/// Owns both realtime routes and rolls back system defaults on a stop or a failed start.
@MainActor
final class VirtualAudioMixer {
    enum Failure: LocalizedError {
        case driverMissing, alreadyRunning, microphonePermission, deviceChanged, route(String, OSStatus)
        case defaultDevice, restoreDefaults

        var errorDescription: String? {
            switch self {
            case .driverMissing: "Установи драйвер AG Media и перезагрузи Mac."
            case .alreadyRunning: "Виртуальный микшер уже открыт в другом экземпляре AG Media."
            case .microphonePermission: "Разреши доступ к микрофону для AG Media в настройках конфиденциальности macOS."
            case .deviceChanged: "Физический микрофон или наушники недоступны. Выбери подключённое устройство."
            case let .route(name, status): "Не удалось открыть маршрут «\(name)» (Core Audio \(status))."
            case .defaultDevice: "macOS не переключила одно из системных устройств."
            case .restoreDefaults: "Не удалось восстановить системный звук. Выбери физические устройства в настройках macOS."
            }
        }
    }

    private let headphonesIsolation: MixerIsolation
    private let microphoneIsolation: MixerIsolation
    var incomingStatus: String { headphonesIsolation.status }
    var outgoingStatus: String { microphoneIsolation.status }

    init(origin: URL, token: String) {
        headphonesIsolation = MixerIsolation(origin: origin, token: token)
        microphoneIsolation = MixerIsolation(origin: origin, token: token)
    }

    var running: Bool { incoming != nil && outgoing != nil }
    var incomingLevel: Float { AGMixerPeak(incoming) }
    var outgoingLevel: Float { AGMixerPeak(outgoing) }
    private var incoming: OpaquePointer?
    private var outgoing: OpaquePointer?
    private var lease: Int32 = -1
    private var devices: [(id: AudioDeviceID, uid: String, rate: Double)] = []

    private let folder = FileManager.default.homeDirectoryForCurrentUser
        .appendingPathComponent("Library/Application Support/Voice Studio/Virtual Mixer", isDirectory: true)
    private var journal: URL { folder.appendingPathComponent("previous-devices.json") }

    /// Acquire permission, bind both routes, then expose them as the system defaults.
    func start(mic: MixerDevices.Device, headphones: MixerDevices.Device,
               suppressIncoming: MixerCleanup, suppressOutgoing: MixerCleanup) async throws {
        guard MixerDevices.driverReady else { throw Failure.driverMissing }
        guard await AVCaptureDevice.requestAccess(for: .audio) else { throw Failure.microphonePermission }
        try Task.checkCancellation()
        try acquireLease()
        do {
            guard restore() else { throw Failure.restoreDefaults }
            try rememberDefaults(mic: mic, headphones: headphones)
            guard let returnID = MixerDevices.id(MixerDevices.returnInput),
                  let feedID = MixerDevices.id(MixerDevices.feedOutput) else { throw Failure.driverMissing }
            devices = try [(returnID, MixerDevices.returnInput), (feedID, MixerDevices.feedOutput),
                           (mic.id, mic.uid), (headphones.id, headphones.uid)].map { id, uid in
                guard MixerDevices.uid(id) == uid, MixerDevices.isAlive(id), let rate = MixerDevices.sampleRate(id) else {
                    throw Failure.deviceChanged
                }
                return (id, uid, rate)
            }
            incoming = try makeRoute(returnID, headphones.id, suppressIncoming, "Наушники")
            outgoing = try makeRoute(mic.id, feedID, suppressOutgoing, "Микрофон", voiceOutput: true)
            setSuppression(incoming: suppressIncoming, outgoing: suppressOutgoing)
            for kind in MixerDevices.Default.allCases {
                guard let id = MixerDevices.id(kind.virtualUID), MixerDevices.set(kind, id) else { throw Failure.defaultDevice }
            }
        } catch {
            if !stop() { throw Failure.restoreDefaults }
            throw error
        }
    }

    /// Change the suppression strengths independently while keeping both devices open.
    func setSuppression(incoming: MixerCleanup, outgoing: MixerCleanup) {
        guard let headphones = self.incoming, let mic = self.outgoing else { return }
        headphonesIsolation.configure(headphones, mode: incoming)
        microphoneIsolation.configure(mic, mode: outgoing, reference: headphones)
    }

    /// A disappearing or renegotiated endpoint requires binding new HAL units.
    func devicesStillMatch() -> Bool {
        devices.allSatisfy {
            MixerDevices.uid($0.id) == $0.uid && MixerDevices.isAlive($0.id)
                && MixerDevices.sampleRate($0.id) == $0.rate
        }
    }

    /// Restore defaults before tearing down, keeping a recovery record if macOS refuses.
    @discardableResult
    func stop() -> Bool {
        guard lease >= 0 else { return true }
        microphoneIsolation.stop()
        headphonesIsolation.stop()
        let restored = restore()
        AGMixerStop(incoming)
        AGMixerStop(outgoing)
        incoming = nil
        outgoing = nil
        devices = []
        close(lease)
        lease = -1
        return restored
    }

    /// Recover defaults after an interrupted previous process, with no active permission request.
    func recover() throws {
        try acquireLease()
        guard stop() else { throw Failure.restoreDefaults }
    }

    /// Arm isolation before the first render callback, including on startup from saved settings.
    private func makeRoute(_ source: AudioDeviceID, _ sink: AudioDeviceID, _ mode: MixerCleanup,
                           _ name: String, voiceOutput: Bool = false) throws -> OpaquePointer {
        var status: OSStatus = noErr
        guard let route = AGMixerStartIsolated(source, sink, mode.strength, mode == .isolation, voiceOutput, &status) else {
            throw Failure.route(name, status)
        }
        return route
    }

    /// Serialize routing across workspaces using an OS-released advisory lock.
    private func acquireLease() throws {
        guard lease < 0 else { throw Failure.alreadyRunning }
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true,
                                                attributes: [.posixPermissions: 0o700])
        let descriptor = open(folder.appendingPathComponent("routing.lock").path,
                              O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0o600)
        guard descriptor >= 0 else {
            throw CocoaError(.fileWriteNoPermission)
        }
        guard flock(descriptor, LOCK_EX | LOCK_NB) == 0 else {
            close(descriptor)
            throw Failure.alreadyRunning
        }
        lease = descriptor
    }

    /// Save stable UIDs before changing any defaults. The selected physical device is the fallback.
    private func rememberDefaults(mic: MixerDevices.Device, headphones: MixerDevices.Device) throws {
        var values: [String: String] = [:]
        for kind in MixerDevices.Default.allCases {
            let old = MixerDevices.current(kind).flatMap(MixerDevices.uid)
            let fallback = kind == .input ? mic.uid : headphones.uid
            values[kind.rawValue] = old.flatMap { $0.hasPrefix("ag.media.mixer.") ? nil : $0 } ?? fallback
        }
        let record = try JSONEncoder().encode(values)
        try record.write(to: journal, options: .atomic)
    }

    /// Revert only defaults still pointing at our own devices, preserving external changes.
    private func restore() -> Bool {
        guard FileManager.default.fileExists(atPath: journal.path) else { return true }
        guard let data = try? Data(contentsOf: journal),
              let remembered = try? JSONDecoder().decode([String: String].self, from: data) else { return false }
        var restored = true
        for kind in MixerDevices.Default.allCases {
            guard let current = MixerDevices.current(kind), MixerDevices.uid(current) == kind.virtualUID else { continue }
            let original = remembered[kind.rawValue].flatMap(MixerDevices.id).flatMap { MixerDevices.isAlive($0) ? $0 : nil }
            let available = MixerDevices.physical(kind.scope)
            let builtIn = available.first { $0.uid.hasPrefix("BuiltIn") }
            let fallback = builtIn?.id ?? available.first?.id
            if let target = original ?? fallback, MixerDevices.set(kind, target) { continue }
            restored = false
        }
        if restored {
            do { try FileManager.default.removeItem(at: journal) }
            catch { return false }
        }
        return restored
    }
}
