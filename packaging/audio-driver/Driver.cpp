#include <aspl/Driver.hpp>
#include <mach/mach_time.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>

namespace {
constexpr unsigned SampleRate = 48000;
constexpr unsigned Period = 512;
constexpr unsigned BridgeFrames = 2048;
constexpr unsigned Capacity = 16384;
constexpr unsigned StereoBytes = 2 * sizeof(float);
static_assert(std::atomic<uint64_t>::is_always_lock_free);

// All four endpoints share a clock. Individual reads can repeat or overlap
// because different applications may be using the virtual microphone.
class AudioPipe {
    struct Slot {
        std::atomic<uint64_t> frame{0};
        std::atomic<uint64_t> samples{0};
    };

public:
    void write(double timestamp, const void* data, unsigned bytes) {
        if (!valid(timestamp)) return;
        auto frame = static_cast<uint64_t>(std::llround(timestamp));
        const auto* source = static_cast<const char*>(data);
        for (unsigned offset = 0; offset + StereoBytes <= bytes; offset += StereoBytes, frame++) {
            auto& slot = slots[frame & (Capacity - 1)];
            uint64_t samples;
            std::memcpy(&samples, source + offset, sizeof(samples));
            // Invalidate the slot before reuse. Readers can detect a wrap in flight.
            slot.frame.store(0);
            slot.samples.store(samples);
            slot.frame.store(frame + 1);
        }
    }

    void read(double timestamp, void* data, unsigned bytes) const {
        auto* destination = static_cast<char*>(data);
        const double delayed = timestamp - BridgeFrames;
        if (!valid(delayed)) {
            std::memset(destination, 0, bytes);
            return;
        }
        auto frame = static_cast<uint64_t>(std::llround(delayed));
        for (unsigned offset = 0; offset < bytes; offset += StereoBytes, frame++) {
            const auto& slot = slots[frame & (Capacity - 1)];
            uint64_t samples = 0;
            if (slot.frame.load() == frame + 1) {
                const auto candidate = slot.samples.load();
                if (slot.frame.load() == frame + 1) samples = candidate;
            }
            std::memcpy(destination + offset, &samples, std::min<unsigned>(StereoBytes, bytes - offset));
        }
    }

private:
    static bool valid(double timestamp) { return timestamp >= 0 && timestamp < 1e15; }
    std::array<Slot, Capacity> slots;
};

struct SharedClock {
    const uint64_t origin = mach_absolute_time();
    const double ticksPerFrame = [] {
        mach_timebase_info_data_t base{};
        mach_timebase_info(&base);
        return 1e9 * base.denom / (base.numer * double(SampleRate));
    }();
};

class Endpoint final : public aspl::Device {
public:
    Endpoint(const std::shared_ptr<const aspl::Context>& context, const aspl::DeviceParameters& parameters,
             const std::shared_ptr<const SharedClock>& clock, bool hidden)
        : Device(context, parameters), clock(clock), hidden(hidden) {}

    bool GetIsHidden() const override { return hidden; }

protected:
    // Give every endpoint the same host-time origin even if their clients start separately.
    OSStatus GetZeroTimeStampImpl(UInt32, Float64* sampleTime, UInt64* hostTime, UInt64* seed) override {
        const auto cycles = static_cast<uint64_t>((mach_absolute_time() - clock->origin) /
                                                   (Period * clock->ticksPerFrame));
        *sampleTime = static_cast<double>(cycles) * Period;
        *hostTime = clock->origin + static_cast<uint64_t>(*sampleTime * clock->ticksPerFrame);
        *seed = 1;
        return noErr;
    }

private:
    std::shared_ptr<const SharedClock> clock;
    bool hidden;
};

class PipeIO final : public aspl::IORequestHandler {
public:
    explicit PipeIO(const std::shared_ptr<AudioPipe>& pipe) : pipe(pipe) {}

    void OnReadClientInput(const std::shared_ptr<aspl::Client>&, const std::shared_ptr<aspl::Stream>&,
                           Float64, Float64 time, void* bytes, UInt32 count) override {
        pipe->read(time, bytes, count);
    }

    void OnWriteMixedOutput(const std::shared_ptr<aspl::Stream>&, Float64, Float64 time,
                            const void* bytes, UInt32 count) override {
        pipe->write(time, bytes, count);
    }

private:
    std::shared_ptr<AudioPipe> pipe;
};

/// Add one directional device. Only public endpoints appear in the device picker.
void addEndpoint(const std::shared_ptr<aspl::Plugin>& plugin, const std::shared_ptr<const SharedClock>& clock,
                 const std::shared_ptr<AudioPipe>& pipe, const char* name, const char* uid,
                 aspl::Direction direction, bool hidden) {
    aspl::DeviceParameters parameters;
    parameters.Name = name;
    parameters.DeviceUID = uid;
    parameters.ModelUID = "ag.media.studio.virtual-mixer";
    parameters.Manufacturer = "AG Media";
    parameters.SampleRate = SampleRate;
    parameters.ZeroTimeStampPeriod = Period;
    parameters.Latency = direction == aspl::Direction::Input ? BridgeFrames : 0;
    parameters.ClockDomain = 0x41474d58; // All AG Media endpoints use the same host time.
    parameters.CanBeDefault = !hidden;
    parameters.CanBeDefaultForSystemSounds = !hidden && direction == aspl::Direction::Output;
    auto device = std::make_shared<Endpoint>(plugin->GetContext(), parameters, clock, hidden);

    aspl::StreamParameters stream;
    stream.Direction = direction;
    stream.Format = {
        SampleRate, kAudioFormatLinearPCM, kAudioFormatFlagsNativeFloatPacked,
        StereoBytes, 1, StereoBytes, 2, 32, 0,
    };
    if (parameters.CanBeDefaultForSystemSounds) {
        device->AddStreamWithControlsAsync(stream);
    } else {
        device->AddStreamAsync(stream);
    }
    device->SetIOHandler(std::make_shared<PipeIO>(pipe));
    plugin->AddDevice(device);
}

/// Pair separate playback and microphone pipes without an internal feedback route.
std::shared_ptr<aspl::Driver> createDriver() {
    auto context = std::make_shared<aspl::Context>();
    auto plugin = std::make_shared<aspl::Plugin>(context);
    auto clock = std::make_shared<SharedClock>();
    auto outgoing = std::make_shared<AudioPipe>();
    auto incoming = std::make_shared<AudioPipe>();
    addEndpoint(plugin, clock, incoming, "AG Media — Наушники", "ag.media.mixer.headphones", aspl::Direction::Output, false);
    addEndpoint(plugin, clock, incoming, "AG Media Playback Return", "ag.media.mixer.playback-return", aspl::Direction::Input, true);
    addEndpoint(plugin, clock, outgoing, "AG Media Microphone Feed", "ag.media.mixer.microphone-feed", aspl::Direction::Output, true);
    addEndpoint(plugin, clock, outgoing, "AG Media — Микрофон", "ag.media.mixer.microphone", aspl::Direction::Input, false);
    return std::make_shared<aspl::Driver>(context, plugin);
}
}

extern "C" __attribute__((visibility("default"))) void* AGMediaAudioDriverFactory(CFAllocatorRef, CFUUIDRef type) {
    if (!type || !CFEqual(type, kAudioServerPlugInTypeUUID)) return nullptr;
    static const auto driver = createDriver();
    return driver->GetReference();
}
