#include <CoreAudio/AudioServerPlugIn.h>
#include <dlfcn.h>

#include <array>
#include <cassert>
#include <cstdio>

namespace {
constexpr unsigned Frames = 64;
constexpr unsigned Delay = 2048;
using Samples = std::array<float, Frames * 2>;

template <class T>
T property(AudioServerPlugInDriverRef driver, AudioObjectID object, AudioObjectPropertySelector selector,
           AudioObjectPropertyScope scope = kAudioObjectPropertyScopeGlobal,
           UInt32 qualifierSize = 0, const void* qualifier = nullptr) {
    const AudioObjectPropertyAddress address{selector, scope, kAudioObjectPropertyElementMain};
    T result{};
    UInt32 bytes = sizeof(result);
    assert((*driver)->GetPropertyData(driver, object, 0, &address, qualifierSize, qualifier,
                                      sizeof(result), &bytes, &result) == noErr);
    assert(bytes == sizeof(result));
    return result;
}

struct Endpoint {
    AudioObjectID device, stream;
};

Endpoint endpoint(AudioServerPlugInDriverRef driver, CFStringRef uid, bool input, bool hidden) {
    const auto device = property<AudioObjectID>(driver, kAudioObjectPlugInObject,
        kAudioPlugInPropertyTranslateUIDToDevice, kAudioObjectPropertyScopeGlobal, sizeof(uid), &uid);
    assert(device != kAudioObjectUnknown);
    assert(property<UInt32>(driver, device, kAudioDevicePropertyIsHidden) == hidden);
    const auto inputScope = kAudioObjectPropertyScopeInput;
    const auto outputScope = kAudioObjectPropertyScopeOutput;
    const AudioObjectPropertyAddress other{kAudioDevicePropertyStreams, input ? outputScope : inputScope,
                                           kAudioObjectPropertyElementMain};
    UInt32 size = 1;
    assert((*driver)->GetPropertyDataSize(driver, device, 0, &other, 0, nullptr, &size) == noErr);
    assert(size == 0);
    const auto stream = property<AudioObjectID>(driver, device, kAudioDevicePropertyStreams,
                                                input ? inputScope : outputScope);
    const auto format = property<AudioStreamBasicDescription>(driver, stream, kAudioStreamPropertyPhysicalFormat);
    assert(format.mSampleRate == 48000 && format.mChannelsPerFrame == 2);
    assert(format.mBytesPerFrame == 2 * sizeof(float));
    assert(format.mFormatFlags & kAudioFormatFlagIsFloat);
    return {device, stream};
}

void transfer(AudioServerPlugInDriverRef driver, Endpoint endpoint, bool read, double timestamp, Samples& samples) {
    AudioServerPlugInIOCycleInfo cycle{};
    cycle.mInputTime.mSampleTime = timestamp;
    cycle.mOutputTime.mSampleTime = timestamp;
    const UInt32 operation = read ? kAudioServerPlugInIOOperationReadInput : kAudioServerPlugInIOOperationWriteMix;
    assert((*driver)->DoIOOperation(driver, endpoint.device, endpoint.stream, 123, operation, Frames,
                                    &cycle, samples.data(), nullptr) == noErr);
}
}

int main(int argc, char* argv[]) {
    assert(argc == 2);
    const auto library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!library) {
        std::fprintf(stderr, "%s\n", dlerror());
        return 1;
    }
    using Factory = void* (*)(CFAllocatorRef, CFUUIDRef);
    const auto factory = reinterpret_cast<Factory>(dlsym(library, "AGMediaAudioDriverFactory"));
    assert(factory && factory(nullptr, nullptr) == nullptr);
    const auto driver = static_cast<AudioServerPlugInDriverRef>(factory(nullptr, kAudioServerPlugInTypeUUID));
    assert(driver);

    const auto headphones = endpoint(driver, CFSTR("ag.media.mixer.headphones"), false, false);
    const auto playbackReturn = endpoint(driver, CFSTR("ag.media.mixer.playback-return"), true, true);
    const auto microphoneFeed = endpoint(driver, CFSTR("ag.media.mixer.microphone-feed"), false, true);
    const auto microphone = endpoint(driver, CFSTR("ag.media.mixer.microphone"), true, false);
    Samples left{}, right{}, heard{};
    for (unsigned i = 0; i < left.size(); i++) {
        left[i] = float(i) / 256;
        right[i] = -float(i) / 256;
    }
    constexpr auto stamp = 32768.0;
    transfer(driver, headphones, false, stamp, left);
    transfer(driver, microphone, true, stamp + Delay, heard);
    assert(heard == Samples{});
    transfer(driver, microphoneFeed, false, stamp, right);
    transfer(driver, playbackReturn, true, stamp + Delay, heard);
    assert(heard == left);
    transfer(driver, microphone, true, stamp + Delay, heard);
    assert(heard == right);
    transfer(driver, microphone, true, stamp + Delay, heard);
    assert(heard == right); // A second client can read the same time range.
    transfer(driver, microphone, true, stamp + Delay + Frames, heard);
    assert(heard == Samples{});
    constexpr auto ringWrap = 16384.0;
    transfer(driver, microphoneFeed, false, stamp + ringWrap, left);
    transfer(driver, microphone, true, stamp + Delay, heard);
    assert(heard == Samples{});
    transfer(driver, microphone, true, stamp + Delay + ringWrap, heard);
    assert(heard == left);
    std::puts("Four directional devices, stereo transfer, isolated paths, repeated reads, and stale buffer rejection passed.");
}
