// Exercise the render callback without opening a physical microphone or speaker.
#include "../../packaging/native/MixerBridge.c"
#include <assert.h>
#include <stdio.h>

static void run_rate_pair(double inputRate, double outputRate) {
    AGMixerRoute route = {0};
    route.outputChannels = 2;
    route.step = inputRate / outputRate;
    route.target = (uint64_t)(inputRate * 0.022);
    uint64_t produced = route.target;
    for (uint64_t i = 0; i < produced; i++) {
        route.ring[i][0] = .25f;
        route.ring[i][1] = -.5f;
    }
    atomic_store(&route.writeFrame, produced);
    float pcm[256 * 2];
    const unsigned frames = 256;
    AudioBufferList buffers = { .mNumberBuffers = 1, .mBuffers = {{2, sizeof(pcm), pcm}} };
    double fractional = 0;
    for (unsigned block = 0; block < 600; block++) {
        assert(playback(&route, NULL, NULL, 0, frames, &buffers) == noErr);
        assert(atomic_load(&route.peak) == .5f);
        for (unsigned i = 0; i < frames; i++) assert(pcm[2 * i] == .25f && pcm[2 * i + 1] == -.5f);
        fractional += frames * route.step * 1.0005; // Independent source clock.
        unsigned refill = (unsigned)fractional;
        fractional -= refill;
        for (unsigned i = 0; i < refill; i++, produced++) {
            float *pair = route.ring[produced & (RingFrames - 1)];
            pair[0] = .25f;
            pair[1] = -.5f;
        }
        atomic_store(&route.writeFrame, produced);
    }
    assert(produced - atomic_load(&route.readFrame) < 2 * route.target);
    for (unsigned block = 0; block < 20; block++) {
        assert(playback(&route, NULL, NULL, 0, frames, &buffers) == noErr);
    }
    for (unsigned i = 0; i < frames * 2; i++) assert(pcm[i] == 0);
    assert(!route.buffered && atomic_load(&route.peak) == 0);
}

int main(void) {
    run_rate_pair(44100, 48000);
    run_rate_pair(48000, 44100);
    puts("Both 44.1/48 kHz render paths passed with 500 ppm clock skew and forced underrun.");
}
