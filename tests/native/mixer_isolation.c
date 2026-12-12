// Feed synthetic blocks through the real render callback, without binding any Core Audio device.
#include "../../packaging/native/MixerBridge.c"
#include <assert.h>
#include <stdio.h>

/// Build a route with independent left and right input and the model initially enabled.
static AGMixerRoute *fixture(unsigned rate, unsigned channels) {
    AGMixerRoute *route = calloc(1, sizeof(*route));
    assert(route);
    route->outputChannels = channels;
    route->target = 4096;
    route->step = 1;
    AGMixerNoiseInit(&route->noise, rate);
    isolationInit(&route->isolation, rate);
    AGMixerSetIsolation(route, true);
    for (unsigned i = 0; i < route->target; i++) {
        route->ring[i][0] = .25f;
        route->ring[i][1] = .5f;
    }
    return route;
}

/// Refill one callback at nominal clock speed and inspect every physical output sample.
static void render(AGMixerRoute *route, unsigned frames, float left, float right) {
    float output[4096];
    const unsigned channels = route->outputChannels;
    assert(frames * channels <= sizeof(output) / sizeof(*output));
    AudioBufferList buffers = { .mNumberBuffers = 1, .mBuffers = {{channels, sizeof(output), output}} };
    atomic_store(&route->readFrame, 0);
    atomic_store(&route->writeFrame, route->target);
    assert(playback(route, NULL, NULL, 0, frames, &buffers) == noErr);
    for (unsigned i = 0; i < frames; i++) {
        assert(output[i * channels] == left);
        if (channels == 2) assert(output[i * channels + 1] == right);
    }
    assert(AGMixerPeak(route) == fmaxf(fabsf(left), fabsf(right)));
}

/// Verify dry input, wet playback, actual reference, underrun and two rapid mode changes.
static void check_route(unsigned rate, unsigned channels) {
    AGMixerRoute *route = fixture(rate, channels);
    int16_t block[161];
    const unsigned frames = rate / 100;
    assert(AGMixerWriteIsolation(route, block, 160) == 0);
    render(route, frames, 0, 0);
    assert(AGMixerReadReference(route, block, 161) == 160);
    for (unsigned i = 0; i < 160; i++) assert(block[i] == 0);
    assert(AGMixerReadIsolation(route, block, 161) == 160);
    for (unsigned i = 0; i < 160; i++) {
        assert(block[i] == 12288);
        block[i] = -4096;
    }
    assert(AGMixerWriteIsolation(route, block, 160) == 160);
    render(route, frames, -.125f, -.125f);
    assert(AGMixerReadReference(route, block, 161) == 160);
    for (unsigned i = 0; i < 160; i++) assert(block[i] == -4096);
    render(route, frames, 0, 0);
    assert(AGMixerWriteIsolation(route, block, 160) == 160);
    AGMixerSetIsolation(route, false);
    AGMixerSetIsolation(route, true);
    assert(AGMixerReadIsolation(route, block, 161) == 0);
    render(route, frames, 0, 0);
    assert(AGMixerWriteIsolation(route, block, 160) == 0);
    assert(AGMixerReadIsolation(route, block, 161) == 160);
    assert(AGMixerReadIsolation(route, block, 161) == 0);
    AGMixerSetIsolation(route, false);
    assert(AGMixerReadReference(route, NULL, 0) == 0);
    render(route, frames, channels == 1 ? .375f : .25f, .5f);
    assert(AGMixerReadReference(route, block, 161) == 160);
    for (unsigned i = 0; i < 160; i++) assert(block[i] == 12288);
    assert(AGMixerReadIsolation(route, block, 161) == 0);
    assert(AGMixerWriteIsolation(route, block, 160) == 0);
    free(route);
}

/// Simulate a stalled model, then queue two distinct one-second results across the ring boundary.
static void check_backpressure(void) {
    AGMixerRoute *route = fixture(48000, 2);
    int16_t samples[MaxInput + 1];
    for (unsigned i = 0; i < 500; i++) render(route, 480, 0, 0);
    assert(AGMixerReadIsolation(route, samples, MaxInput + 1) == MaxInput);
    assert(AGMixerReadReference(route, samples, MaxInput + 1) == MaxInput);
    for (unsigned i = 0; i < 32000; i++) samples[i] = -8192;
    assert(AGMixerWriteIsolation(route, samples, 32001) == 32000);
    assert(AGMixerWriteIsolation(route, samples, 1) == 0);
    for (unsigned i = 0; i < 100; i++) render(route, 480, -.25f, -.25f);
    for (unsigned i = 0; i < 16000; i++) samples[i] = -16384;
    assert(AGMixerWriteIsolation(route, samples, 16001) == 16000);
    for (unsigned i = 0; i < 99; i++) render(route, 480, -.25f, -.25f);
    // Linear interpolation spans the last device samples before the next worker block.
    render(route, 477, -.25f, -.25f);
    float transition[6];
    AudioBufferList buffer = { .mNumberBuffers = 1, .mBuffers = {{2, sizeof(transition), transition}} };
    assert(playback(route, NULL, NULL, 0, 3, &buffer) == noErr);
    assert(transition[0] == -.25f && transition[2] < -.25f && transition[4] > -.5f);
    for (unsigned i = 0; i < 100; i++) render(route, 480, -.5f, -.5f);
    render(route, 480, 0, 0);
    free(route);
}

/// Ensure a fractional device clock stays aligned when callback boundaries split model samples.
static void check_fractional_clock(void) {
    AGMixerRoute *route = fixture(44100, 2);
    int16_t block[16001];
    for (unsigned i = 0; i < 172; i++) render(route, 256, 0, 0);
    render(route, 68, 0, 0);
    assert(AGMixerReadIsolation(route, block, 16001) == 16000);
    assert(AGMixerReadReference(route, block, 16001) == 16000);
    for (unsigned i = 0; i < 16000; i++) block[i] = 8192;
    assert(AGMixerWriteIsolation(route, block, 16000) == 16000);
    for (unsigned i = 0; i < 172; i++) render(route, 256, .25f, .25f);
    render(route, 68, .25f, .25f);
    render(route, 256, 0, 0);
    assert(AGMixerReadReference(route, block, 16001) == 16001);
    for (unsigned i = 0; i < 16000; i++) assert(block[i] == 8192);
    assert(block[16000] == 0);
    free(route);
}

/// The virtual microphone must boost the actual output even with isolation on.
static void check_voice_output(void) {
    AGMixerRoute *route = fixture(48000, 1);
    route->voiceOutput = true;
    AGMixerVoiceLevelInit(&route->voiceLevel, 48000);
    render(route, 480, 0, 0);
    int16_t block[160];
    assert(AGMixerReadIsolation(route, block, 160) == 160);
    for (unsigned i = 0; i < 160; i++) block[i] = 192;
    assert(AGMixerWriteIsolation(route, block, 160) == 160);
    float samples[480];
    AudioBufferList buffers = {.mNumberBuffers = 1, .mBuffers = {{1, sizeof(samples), samples}}};
    atomic_store(&route->readFrame, 0);
    atomic_store(&route->writeFrame, route->target);
    assert(playback(route, NULL, NULL, 0, 480, &buffers) == noErr);
    assert(samples[479] > .04f && samples[479] < .84f);
    assert(AGMixerPeak(route) < .84f && AGMixerPeak(route) > .04f);
    free(route);
}

int main(void) {
    check_voice_output();
    check_route(48000, 2);
    check_route(44100, 1);
    check_route(8000, 2);
    check_route(192000, 2);
    check_backpressure();
    check_fractional_clock();
    puts("Isolated mono/stereo playback, reference, bypass, reset, stall and queue wrap passed.");
}
