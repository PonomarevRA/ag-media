#include "MixerDSP.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>

/// Quiet signals should survive progressively better as the mix is reduced.
static void check_levels(void) {
    const float levels[] = {0, 0.35f, 0.70f, 1};
    double previous = 1;
    for (unsigned j = 0; j < 4; j++) {
        AGMixerNoise state;
        AGMixerNoiseInit(&state, 48000);
        double energy = 0, dry = 0;
        for (int i = 0; i < 96000; i++) {
            float value = 0.0004f * sinf(i * 0.11f);
            float pair[] = {value, value};
            AGMixerNoiseFrame(&state, levels[j], pair);
            if (i >= 48000) {
                energy += pair[0] * pair[0];
                dry += value * value;
            }
        }
        assert(state.mix == levels[j] && energy < previous && energy > 0);
        printf("mix %.2f: quiet test signal %+.2f dB\n", levels[j], 10 * log10(energy / dry));
        previous = energy;
        float pair[] = {0, 0};
        AGMixerNoiseFrame(&state, 0.5f, pair);
        assert(fabsf(state.mix - levels[j]) <= state.mixStep + 1e-6f);
    }
}

/// Verify the virtual microphone level controller after a sustained quiet input.
static void check_voice_level(void) {
    AGMixerVoiceLevel level;
    AGMixerVoiceLevelInit(&level, 48000);
    double before = 0, after = 0;
    for (unsigned index = 0; index < 48000; index++) {
        const float input = .006f * sinf(index * .057f);
        float pair[2] = {input, .5f * input};
        AGMixerVoiceLevelFrame(&level, pair);
        assert(fabsf(pair[0] * .5f - pair[1]) < 1e-6f);
        if (index >= 24000) {
            before += input * input;
            after += pair[0] * pair[0];
        }
    }
    const double gain = 10 * log10(after / before);
    printf("Quiet microphone level %+.2f dB\n", gain);
    assert(gain >= 20 && gain <= 26.1);
    float peak[2] = {1, -.5f};
    AGMixerVoiceLevelFrame(&level, peak);
    assert(fabsf(peak[0] - .84f) < 1e-6f && fabsf(peak[1] + .42f) < 1e-6f);
    AGMixerVoiceLevelInit(&level, 48000);
    float background[2] = {.0005f, 0};
    AGMixerVoiceLevelFrame(&level, background);
    assert(background[0] == .0005f && background[1] == 0);
}

int main(void) {
    check_voice_level();
    check_levels();
    for (unsigned rate = 44100; rate <= 48000; rate += 3900) {
        AGMixerNoise noise, dryRoute;
        AGMixerNoiseInit(&noise, rate);
        AGMixerNoiseInit(&dryRoute, rate);
        double dryNoise = 0, wetNoise = 0, dryForeground = 0, wetForeground = 0;
        for (unsigned i = 0; i < rate * 9; i++) {
            const double t = (double)i / rate;
            const float background = 0.006f * sin(2 * 3.141592653589793 * 60 * t)
                                   + 0.001f * sin(2 * 3.141592653589793 * 4000 * t);
            const float voiceLike = i < rate * 7 ? 0 : 0.13f * sin(2 * 3.141592653589793 * 210 * t)
                                                      + 0.055f * sin(2 * 3.141592653589793 * 880 * t);
            float pair[] = {background + voiceLike, (background + voiceLike) * 0.5f};
            float bypass[] = {pair[0], pair[1]};
            AGMixerNoiseFrame(&dryRoute, false, bypass);
            assert(pair[0] == bypass[0] && pair[1] == bypass[1]);
            AGMixerNoiseFrame(&noise, true, pair);
            assert(fabsf(pair[0] * 0.5f - pair[1]) < 1e-6f);
            if (i >= rate * 6 && i < rate * 7) {
                wetNoise += pair[0] * pair[0];
                dryNoise += bypass[0] * bypass[0];
            } else if (i >= rate * 8) {
                wetForeground += pair[0] * pair[0];
                dryForeground += bypass[0] * bypass[0];
            }
        }
        const double noiseDecibels = 10 * log10(wetNoise / dryNoise);
        const double foregroundDecibels = 10 * log10(wetForeground / dryForeground);
        printf("%u Hz: stationary background %+.2f dB, foreground %+.2f dB\n",
               rate, noiseDecibels, foregroundDecibels);
        assert(noiseDecibels < -8 && foregroundDecibels > -1);
        for (unsigned i = 0; i < rate / 30; i++) {
            float pair[] = {.05f, .025f};
            AGMixerNoiseFrame(&noise, false, pair);
        }
        assert(noise.mix == 0);
    }
}
