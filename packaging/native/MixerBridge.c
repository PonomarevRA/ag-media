#include "MixerBridge.h"
#include "MixerDSP.h"
#include <AudioUnit/AudioUnit.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { RingFrames = 32768, ScratchFrames = 4096 };

struct AGMixerRoute {
    AudioUnit input, output;
    _Atomic uint64_t readFrame, writeFrame;
    _Atomic bool suppress;
    _Atomic(float) peak;
    unsigned inputChannels, outputChannels;
    double step, fraction;
    uint64_t target;
    bool buffered;
    AGMixerNoise noise;
    float ring[RingFrames][2];
    float scratch[ScratchFrames * 2];
};

/// Return float PCM for the client side of an AUHAL bus.
static AudioStreamBasicDescription pcm(double rate, unsigned channels) {
    return (AudioStreamBasicDescription){
        .mSampleRate = rate, .mFormatID = kAudioFormatLinearPCM,
        .mFormatFlags = kAudioFormatFlagsNativeFloatPacked,
        .mBytesPerPacket = channels * sizeof(float), .mFramesPerPacket = 1,
        .mBytesPerFrame = channels * sizeof(float), .mChannelsPerFrame = channels, .mBitsPerChannel = 32,
    };
}

/// Append captured frames without blocking the audio callback or overwriting unread samples.
static OSStatus capture(void *context, AudioUnitRenderActionFlags *flags, const AudioTimeStamp *time,
                        UInt32 bus, UInt32 frames, AudioBufferList *unused) {
    AGMixerRoute *route = context;
    if (frames > ScratchFrames) return kAudioUnitErr_TooManyFramesToProcess;
    AudioBufferList buffer = { .mNumberBuffers = 1,
        .mBuffers = {{route->inputChannels, frames * route->inputChannels * sizeof(float), route->scratch}} };
    const OSStatus status = AudioUnitRender(route->input, flags, time, 1, frames, &buffer);
    if (status != noErr) return status;
    const uint64_t read = atomic_load_explicit(&route->readFrame, memory_order_acquire);
    uint64_t write = atomic_load_explicit(&route->writeFrame, memory_order_relaxed);
    if (write - read + frames > RingFrames) return noErr;
    for (UInt32 frame = 0; frame < frames; frame++, write++) {
        float *target = route->ring[write & (RingFrames - 1)];
        const float *source = route->scratch + frame * route->inputChannels;
        target[0] = source[0];
        target[1] = source[route->inputChannels - 1];
    }
    atomic_store_explicit(&route->writeFrame, write, memory_order_release);
    return noErr;
}

/// Render with fractional resampling and slow queue-depth correction for independent clocks.
static OSStatus playback(void *context, AudioUnitRenderActionFlags *flags, const AudioTimeStamp *time,
                         UInt32 bus, UInt32 frames, AudioBufferList *buffers) {
    AGMixerRoute *route = context;
    const unsigned channels = route->outputChannels;
    if (buffers->mNumberBuffers != 1 || !buffers->mBuffers[0].mData ||
        buffers->mBuffers[0].mDataByteSize < frames * channels * sizeof(float)) return kAudio_ParamError;
    float *output = buffers->mBuffers[0].mData;
    const uint64_t write = atomic_load_explicit(&route->writeFrame, memory_order_acquire);
    uint64_t read = atomic_load_explicit(&route->readFrame, memory_order_relaxed);
    if (write - read > route->target * 4) {
        read = write - route->target;
        route->fraction = 0;
    }
    const double correction = fmax(-0.004, fmin(0.004, ((double)(write - read) - route->target) / (200.0 * route->target)));
    const double step = route->step * (1 + correction);
    const bool suppress = atomic_load_explicit(&route->suppress, memory_order_relaxed);
    unsigned frame = 0;
    float peak = 0;
    if (route->buffered || write - read >= route->target) {
        for (; frame < frames && write - read > (uint64_t)ceil(step) + 1; frame++) {
            const float *a = route->ring[read & (RingFrames - 1)];
            const float *b = route->ring[(read + 1) & (RingFrames - 1)];
            float sample[2];
            for (int channel = 0; channel < 2; channel++) {
                sample[channel] = a[channel] + (float)route->fraction * (b[channel] - a[channel]);
            }
            AGMixerNoiseFrame(&route->noise, suppress, sample);
            if (channels == 1) {
                output[frame] = 0.5f * (sample[0] + sample[1]);
            } else {
                output[frame * 2] = sample[0];
                output[frame * 2 + 1] = sample[1];
            }
            peak = fmaxf(peak, fmaxf(fabsf(sample[0]), fabsf(sample[1])));
            route->fraction += step;
            const uint64_t advance = (uint64_t)route->fraction;
            read += advance;
            route->fraction -= advance;
        }
    }
    route->buffered = frame == frames;
    if (frame < frames) memset(output + frame * channels, 0, (frames - frame) * channels * sizeof(float));
    atomic_store_explicit(&route->readFrame, read, memory_order_release);
    atomic_store_explicit(&route->peak, peak, memory_order_relaxed);
    return noErr;
}

/// Bind a Core Audio HAL unit to one physical or virtual endpoint before configuring its format.
static OSStatus bind(AudioUnit *unit, AudioDeviceID device, bool input, AudioStreamBasicDescription *hardware) {
    const AudioComponentDescription description = {
        kAudioUnitType_Output, kAudioUnitSubType_HALOutput, kAudioUnitManufacturer_Apple, 0, 0,
    };
    const AudioComponent component = AudioComponentFindNext(NULL, &description);
    if (!component) return kAudioUnitErr_FailedInitialization;
    OSStatus status = AudioComponentInstanceNew(component, unit);
    if (status != noErr) return status;
    const UInt32 enabled = 1, disabled = 0;
    if (input) {
        status = AudioUnitSetProperty(*unit, kAudioOutputUnitProperty_EnableIO, kAudioUnitScope_Input, 1,
                                      &enabled, sizeof(enabled));
        if (status != noErr) return status;
        status = AudioUnitSetProperty(*unit, kAudioOutputUnitProperty_EnableIO, kAudioUnitScope_Output, 0,
                                      &disabled, sizeof(disabled));
        if (status != noErr) return status;
    }
    status = AudioUnitSetProperty(*unit, kAudioOutputUnitProperty_CurrentDevice, kAudioUnitScope_Global, 0,
                                  &device, sizeof(device));
    if (status != noErr) return status;
    UInt32 size = sizeof(*hardware);
    return AudioUnitGetProperty(*unit, kAudioUnitProperty_StreamFormat,
                                input ? kAudioUnitScope_Input : kAudioUnitScope_Output,
                                input ? 1 : 0, hardware, &size);
}

/// Set client format and callback on the appropriate bus before starting I/O.
static OSStatus configure(AGMixerRoute *route, AudioUnit unit, bool input, AudioStreamBasicDescription format) {
    OSStatus status = AudioUnitSetProperty(unit, kAudioUnitProperty_StreamFormat,
                                           input ? kAudioUnitScope_Output : kAudioUnitScope_Input,
                                           input ? 1 : 0, &format, sizeof(format));
    if (status != noErr) return status;
    const AURenderCallbackStruct callback = { input ? capture : playback, route };
    status = AudioUnitSetProperty(unit,
        input ? kAudioOutputUnitProperty_SetInputCallback : kAudioUnitProperty_SetRenderCallback,
        input ? kAudioUnitScope_Global : kAudioUnitScope_Input, 0, &callback, sizeof(callback));
    if (status != noErr) return status;
    return AudioUnitInitialize(unit);
}

AGMixerRoute *AGMixerStart(AudioDeviceID source, AudioDeviceID sink, bool suppressNoise, OSStatus *status) {
    AGMixerRoute *route = calloc(1, sizeof(*route));
    if (!route) {
        *status = kAudioUnitErr_FailedInitialization;
        return NULL;
    }
    atomic_init(&route->readFrame, 0);
    atomic_init(&route->writeFrame, 0);
    atomic_init(&route->peak, 0);
    atomic_init(&route->suppress, suppressNoise);
    AudioStreamBasicDescription input, output;
    *status = bind(&route->input, source, true, &input);
    if (*status != noErr) goto failed;
    *status = bind(&route->output, sink, false, &output);
    if (*status != noErr) goto failed;
    if (input.mSampleRate < 8000 || input.mSampleRate > 192000 ||
        output.mSampleRate < 8000 || output.mSampleRate > 192000 ||
        !input.mChannelsPerFrame || !output.mChannelsPerFrame) {
        *status = kAudioUnitErr_FormatNotSupported;
        goto failed;
    }
    route->inputChannels = input.mChannelsPerFrame > 1 ? 2 : 1;
    route->outputChannels = output.mChannelsPerFrame > 1 ? 2 : 1;
    if (input.mChannelsPerFrame > 2) {
        const SInt32 channels[2] = {0, 1};
        *status = AudioUnitSetProperty(route->input, kAudioOutputUnitProperty_ChannelMap,
                                       kAudioUnitScope_Output, 1, channels, sizeof(channels));
        if (*status != noErr) goto failed;
    }
    route->target = (uint64_t)(input.mSampleRate * 0.022);
    route->step = input.mSampleRate / output.mSampleRate;
    AGMixerNoiseInit(&route->noise, output.mSampleRate);
    *status = configure(route, route->input, true, pcm(input.mSampleRate, route->inputChannels));
    if (*status != noErr) goto failed;
    *status = configure(route, route->output, false, pcm(output.mSampleRate, route->outputChannels));
    if (*status != noErr) goto failed;
    *status = AudioOutputUnitStart(route->input);
    if (*status != noErr) goto failed;
    *status = AudioOutputUnitStart(route->output);
    if (*status != noErr) goto failed;
    return route;

failed:
    AGMixerStop(route);
    return NULL;
}

void AGMixerSetSuppression(AGMixerRoute *route, bool enabled) {
    if (route) atomic_store_explicit(&route->suppress, enabled, memory_order_relaxed);
}

float AGMixerPeak(AGMixerRoute *route) {
    return route ? atomic_load_explicit(&route->peak, memory_order_relaxed) : 0;
}

void AGMixerStop(AGMixerRoute *route) {
    if (!route) return;
    const AudioUnit units[] = { route->output, route->input };
    for (unsigned index = 0; index < sizeof(units) / sizeof(*units); index++) {
        if (!units[index]) continue;
        AudioOutputUnitStop(units[index]);
        AudioUnitUninitialize(units[index]);
        AudioComponentInstanceDispose(units[index]);
    }
    free(route);
}
