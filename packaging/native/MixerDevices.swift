import CoreAudio
import Foundation

/// System-audio topology used by the mixer. HAL IDs are valid only while a device is connected.
enum MixerDevices {
    static let headphones = "ag.media.mixer.headphones"
    static let microphone = "ag.media.mixer.microphone"
    static let returnInput = "ag.media.mixer.playback-return"
    static let feedOutput = "ag.media.mixer.microphone-feed"
    static let system = AudioObjectID(kAudioObjectSystemObject)

    struct Device {
        let id: AudioDeviceID
        let uid: String
        let name: String
    }

    enum Default: String, CaseIterable {
        case input, output, systemOutput
        var selector: AudioObjectPropertySelector {
            switch self {
            case .input: kAudioHardwarePropertyDefaultInputDevice
            case .output: kAudioHardwarePropertyDefaultOutputDevice
            case .systemOutput: kAudioHardwarePropertyDefaultSystemOutputDevice
            }
        }
        var virtualUID: String { self == .input ? microphone : headphones }
        var scope: AudioObjectPropertyScope { self == .input ? kAudioDevicePropertyScopeInput : kAudioDevicePropertyScopeOutput }
    }

    /// Translate a persistent UID, including the two hidden transport devices.
    static func id(_ uid: String) -> AudioDeviceID? {
        let value = uid as CFString
        var address = property(kAudioHardwarePropertyTranslateUIDToDevice)
        var bytes = UInt32(MemoryLayout<AudioDeviceID>.size)
        var id = AudioDeviceID(kAudioObjectUnknown)
        let code = withUnsafePointer(to: value) {
            AudioObjectGetPropertyData(system, &address, UInt32(MemoryLayout<CFString>.size), $0, &bytes, &id)
        }
        return code == noErr && id != kAudioObjectUnknown ? id : nil
    }

    /// Enumerate live physical devices for the requested direction using actual stream scopes.
    static func physical(_ scope: AudioObjectPropertyScope) -> [Device] {
        var address = property(kAudioHardwarePropertyDevices)
        var bytes: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(system, &address, 0, nil, &bytes) == noErr else { return [] }
        var ids = [AudioDeviceID](repeating: 0, count: Int(bytes) / MemoryLayout<AudioDeviceID>.size)
        guard !ids.isEmpty, ids.withUnsafeMutableBytes({
            AudioObjectGetPropertyData(system, &address, 0, nil, &bytes, $0.baseAddress!)
        }) == noErr else { return [] }
        return ids.compactMap { id in
            guard isAlive(id), let uid = uid(id), !uid.hasPrefix("ag.media.mixer."),
                  uint(id, kAudioDevicePropertyTransportType) != kAudioDeviceTransportTypeVirtual,
                  uint(id, kAudioDevicePropertyTransportType) != kAudioDeviceTransportTypeAggregate else { return nil }
            var streams = property(kAudioDevicePropertyStreams, scope)
            var count: UInt32 = 0
            guard AudioObjectGetPropertyDataSize(id, &streams, 0, nil, &count) == noErr, count > 0 else { return nil }
            return Device(id: id, uid: uid, name: string(id, kAudioObjectPropertyName) ?? uid)
        }
    }

    static func uid(_ id: AudioDeviceID) -> String? { string(id, kAudioDevicePropertyDeviceUID) }
    static func isAlive(_ id: AudioDeviceID) -> Bool { uint(id, kAudioDevicePropertyDeviceIsAlive) == 1 }
    static var driverReady: Bool { [headphones, microphone, returnInput, feedOutput].allSatisfy { id($0) != nil } }

    static func sampleRate(_ device: AudioDeviceID) -> Double? {
        var address = property(kAudioDevicePropertyNominalSampleRate)
        var value: Double = 0
        var bytes = UInt32(MemoryLayout<Double>.size)
        return AudioObjectGetPropertyData(device, &address, 0, nil, &bytes, &value) == noErr ? value : nil
    }

    static func current(_ kind: Default) -> AudioDeviceID? { uint(system, kind.selector) }

    /// Switch one system default and verify the selected endpoint.
    static func set(_ kind: Default, _ device: AudioDeviceID) -> Bool {
        if current(kind) == device { return true }
        var address = property(kind.selector)
        var value = device
        return AudioObjectSetPropertyData(system, &address, 0, nil, UInt32(MemoryLayout<AudioDeviceID>.size), &value)
            == noErr && current(kind) == device
    }

    private static func property(_ selector: AudioObjectPropertySelector,
                                 _ scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal) -> AudioObjectPropertyAddress {
        AudioObjectPropertyAddress(mSelector: selector, mScope: scope, mElement: kAudioObjectPropertyElementMain)
    }

    private static func uint(_ id: AudioDeviceID, _ selector: AudioObjectPropertySelector) -> UInt32? {
        var address = property(selector)
        var value: UInt32 = 0
        var bytes = UInt32(MemoryLayout<UInt32>.size)
        return AudioObjectGetPropertyData(id, &address, 0, nil, &bytes, &value) == noErr ? value : nil
    }

    private static func string(_ id: AudioDeviceID, _ selector: AudioObjectPropertySelector) -> String? {
        var address = property(selector)
        var value: Unmanaged<CFString>?
        var bytes = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
        guard AudioObjectGetPropertyData(id, &address, 0, nil, &bytes, &value) == noErr, let value else { return nil }
        return value.takeRetainedValue() as String
    }
}
