#include "MixerBridge.h"
#include "MixerDSP.h"
#include <AudioUnit/AudioUnit.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { RingFrames = 32768, ScratchFrames = 4096 };

// Both models can take over two seconds to load together. Keep extra input
// history during startup without increasing the amount queued for playback.
enum { ModelRate = 16000, QueueSize = 32768, TapSize = 131072,
       MaxBacklog = 2 * ModelRate, MaxInput = 4 * ModelRate };
_Static_assert(ATOMIC_SHORT_LOCK_FREE == 2 && ATOMIC_INT_LOCK_FREE == 2 && ATOMIC_LLONG_LOCK_FREE == 2,
               "Render callbacks require lock-free sample and cursor atomics");

// A slow reader can lose old input, but must never delay playback or race a slot overwrite.
typedef struct {
    _Atomic int16_t samples[TapSize];
    _Atomic uint64_t end;
    uint64_t read; // Only the consumer moves its own cursor.
} AudioTap;

typedef struct {
    AudioTap input, reference;
    _Atomic uint32_t requested, active; // Odd generations enable isolation.
    _Atomic uint64_t firstInput;
    uint32_t workerGeneration;
    int16_t clean[QueueSize];
    _Atomic uint64_t published; // High word tags the generation, low word counts samples.
    _Atomic uint32_t consumed;
    double rate, outputPhase, inputPhase, rawSum, playedSum;
} Isolation;

struct AGMixerRoute {
    AudioUnit input, output;
    _Atomic uint64_t readFrame, writeFrame;
    _Atomic float suppress;
    _Atomic(float) peak;
    unsigned inputChannels, outputChannels;
    double step, fraction;
    uint64_t target;
    bool buffered;
    AGMixerNoise noise;
    AGMixerVoiceLevel voiceLevel;
    bool voiceOutput;
    Isolation isolation;
    float ring[RingFrames][2];
    float scratch[ScratchFrames * 2];
};

/// Initialize the route's zeroed, fixed-size buffers before either device starts.
static void isolationInit(Isolation *state, double rate) {
    state->rate = rate;
    atomic_init(&state->requested, 0);
    atomic_init(&state->active, 0);
    atomic_init(&state->firstInput, 0);
    atomic_init(&state->consumed, 0);
    atomic_init(&state->published, 0);
    atomic_init(&state->input.end, 0);
    atomic_init(&state->reference.end, 0);
    for (unsigned i = 0; i < TapSize; i++) {
        atomic_init(&state->input.samples[i], 0);
        atomic_init(&state->reference.samples[i], 0);
    }
}

/// Keep recent samples only. The spare half of the ring protects a read spanning several callbacks.
static uint32_t readTap(AudioTap *tap, int16_t *dst, uint32_t capacity) {
    const uint64_t end = atomic_load_explicit(&tap->end, memory_order_acquire);
    if (end - tap->read > MaxInput) tap->read = end - MaxInput;
    const uint32_t available = (uint32_t)(end - tap->read);
    const uint32_t count = capacity < available ? capacity : available;
    for (uint32_t i = 0; i < count; i++) {
        dst[i] = atomic_load_explicit(&tap->samples[(tap->read + i) % TapSize], memory_order_relaxed);
    }
    if (atomic_load_explicit(&tap->end, memory_order_acquire) - tap->read > TapSize / 2) return 0;
    tap->read += count;
    return count;
}

void AGMixerSetIsolation(AGMixerRoute *route, bool enabled) {
    if (!route) return;
    Isolation *state = &route->isolation;
    uint32_t generation = atomic_load(&state->requested);
    while ((generation & 1) != enabled) {
        if (atomic_compare_exchange_weak(&state->requested, &generation, generation + 1)) return;
    }
}

uint32_t AGMixerReadIsolation(AGMixerRoute *route, int16_t *dst, uint32_t capacity) {
    if (!route || !dst || !capacity) return 0;
    Isolation *state = &route->isolation;
    const uint32_t generation = atomic_load(&state->requested);
    if (!(generation & 1) || atomic_load(&state->active) != generation) return 0;
    if (state->workerGeneration != generation) state->input.read = atomic_load(&state->firstInput);
    const uint32_t count = readTap(&state->input, dst, capacity);
    if (!count || atomic_load(&state->requested) != generation) return 0;
    state->workerGeneration = generation;
    return count;
}

uint32_t AGMixerWriteIsolation(AGMixerRoute *route, const int16_t *src, uint32_t count) {
    if (!route || !src || !count) return 0;
    Isolation *state = &route->isolation;
    const uint32_t generation = atomic_load(&state->requested);
    if (!(generation & 1) || state->workerGeneration != generation) return 0;
    const uint64_t published = atomic_load(&state->published);
    const uint32_t write = (published >> 32) == generation ? (uint32_t)published : 0;
    const uint32_t used = write - atomic_load(&state->consumed);
    if (used >= MaxBacklog) return 0;
    if (count > MaxBacklog - used) count = MaxBacklog - used;
    for (uint32_t i = 0; i < count; i++) state->clean[(write + i) % QueueSize] = src[i];
    atomic_store(&state->published, ((uint64_t)generation << 32) | (write + count));
    return count;
}

uint32_t AGMixerReadReference(AGMixerRoute *route, int16_t *dst, uint32_t capacity) {
    if (!route) return 0;
    AudioTap *tap = &route->isolation.reference;
    if (!dst && !capacity) tap->read = atomic_load(&tap->end);
    return dst ? readTap(tap, dst, capacity) : 0;
}

/// Interpolate the worker output on the sink clock. Never fall back to the dry route.
static float nextClean(Isolation *state, uint32_t *read, uint32_t end) {
    if (*read == end) {
        state->outputPhase = 0;
        return 0;
    }
    const float a = state->clean[*read % QueueSize];
    const float b = end - *read > 1 ? state->clean[(*read + 1) % QueueSize] : a;
    const float sample = a + (b - a) * (float)(state->outputPhase / state->rate);
    state->outputPhase += ModelRate;
    while (state->outputPhase >= state->rate) {
        state->outputPhase -= state->rate;
        if (*read != end) (*read)++;
    }
    return sample / 32768.f;
}

/// Quantize a weighted average over a single 16 kHz interval.
static int16_t quantize(double sum, double rate) {
    return (int16_t)lrint(fmin(32767, fmax(-32768, sum * 32768 / rate)));
}

/// Tap dry input and final playback on the same clock, including any device underruns.
static float renderIsolation(Isolation *state, uint32_t generation, float *output,
                             UInt32 frames, unsigned channels, float peak, AGMixerVoiceLevel *level) {
    const bool enabled = generation & 1;
    if (!(state->rate >= 8000 && state->rate <= 192000)) {
        // A bare DSP route has no model clock. Never expose dry samples in isolation mode.
        if (enabled) memset(output, 0, frames * channels * sizeof(float));
        return enabled ? 0 : peak;
    }
    uint64_t input = atomic_load_explicit(&state->input.end, memory_order_relaxed);
    uint64_t reference = atomic_load_explicit(&state->reference.end, memory_order_relaxed);
    if (generation != atomic_load(&state->active)) {
        state->outputPhase = state->inputPhase = state->rawSum = state->playedSum = 0;
        atomic_store(&state->consumed, 0);
        atomic_store(&state->firstInput, input);
        atomic_store(&state->active, generation);
    }
    const uint64_t published = atomic_load(&state->published);
    const uint32_t end = (published >> 32) == generation ? (uint32_t)published : 0;
    uint32_t read = atomic_load(&state->consumed);
    if (enabled || level) peak = 0;
    for (UInt32 i = 0; i < frames; i++, output += channels) {
        const float raw = 0.5f * (output[0] + output[channels - 1]);
        if (enabled) {
            output[0] = nextClean(state, &read, end);
            if (channels == 2) output[1] = output[0];
        }
        if (level) {
            float pair[] = {output[0], output[channels - 1]};
            AGMixerVoiceLevelFrame(level, pair);
            output[0] = pair[0];
            if (channels == 2) output[1] = pair[1];
        }
        if (enabled || level) peak = fmaxf(peak, fmaxf(fabsf(output[0]), fabsf(output[channels - 1])));
        const float played = 0.5f * (output[0] + output[channels - 1]);
        // Split a device sample at each model-rate boundary, including fractional rates like 44.1 kHz.
        double remaining = ModelRate;
        while (remaining > 0) {
            const double take = fmin(remaining, state->rate - state->inputPhase);
            remaining -= take;
            state->inputPhase += take;
            state->rawSum += raw * take;
            state->playedSum += played * take;
            if (state->inputPhase < state->rate) continue;
            if (enabled) {
                atomic_store_explicit(&state->input.samples[input++ % TapSize],
                                      quantize(state->rawSum, state->rate), memory_order_relaxed);
            }
            atomic_store_explicit(&state->reference.samples[reference++ % TapSize],
                                  quantize(state->playedSum, state->rate), memory_order_relaxed);
            state->inputPhase = state->rawSum = state->playedSum = 0;
        }
    }
    atomic_store_explicit(&state->input.end, input, memory_order_release);
    atomic_store_explicit(&state->reference.end, reference, memory_order_release);
    atomic_store_explicit(&state->consumed, read, memory_order_release);
    return peak;
}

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
    const uint32_t generation = atomic_load(&route->isolation.requested);
    const float suppress = atomic_load_explicit(&route->suppress, memory_order_relaxed);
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
            if (!(generation & 1)) AGMixerNoiseFrame(&route->noise, suppress, sample);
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
    AGMixerVoiceLevel *level = route->voiceOutput ? &route->voiceLevel : NULL;
    peak = renderIsolation(&route->isolation, generation, output, frames, channels, peak, level);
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

AGMixerRoute *AGMixerStart(AudioDeviceID source, AudioDeviceID sink, float suppressNoise, OSStatus *status) {
    return AGMixerStartIsolated(source, sink, suppressNoise, false, false, status);
}

AGMixerRoute *AGMixerStartIsolated(AudioDeviceID source, AudioDeviceID sink, float suppressNoise,
                                  bool isolate, bool voiceOutput, OSStatus *status) {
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
    if (!isfinite(input.mSampleRate) || !isfinite(output.mSampleRate) ||
        input.mSampleRate < 8000 || input.mSampleRate > 192000 ||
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
    isolationInit(&route->isolation, output.mSampleRate);
    route->voiceOutput = voiceOutput;
    if (voiceOutput) AGMixerVoiceLevelInit(&route->voiceLevel, output.mSampleRate);
    AGMixerSetIsolation(route, isolate);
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

void AGMixerSetSuppression(AGMixerRoute *route, float strength) {
    if (route) atomic_store_explicit(&route->suppress, strength, memory_order_relaxed);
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
