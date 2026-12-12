#include "MixerDSP.h"
#include <math.h>
#include <string.h>

/// Convert a time constant in seconds to a one-pole per-sample coefficient.
static float response(double rate, double seconds) {
    return (float)-expm1(-1.0 / (rate * seconds));
}

void AGMixerVoiceLevelInit(AGMixerVoiceLevel *state, double sampleRate) {
    state->envelope = 0;
    state->attack = response(sampleRate, 0.006);
    state->release = response(sampleRate, 0.115);
}

void AGMixerVoiceLevelFrame(AGMixerVoiceLevel *state, float sample[2]) {
    const float peak = fmaxf(fabsf(sample[0]), fabsf(sample[1]));
    const float coefficient = peak > state->envelope ? state->attack : state->release;
    state->envelope += coefficient * (peak - state->envelope);

    // Low-level room noise should not open the gain controller. Follow the
    // envelope through individual syllables with a slower release.
    const float level = state->envelope;
    const float speech = fminf(1, fmaxf(0, (level - 0.0014f) / 0.0025f));
    const float target = fmaxf(1, 0.19f / fmaxf(level, 0.0095f));
    const float gain = 1 + speech * (target - 1);
    const float scale = peak * gain > 0.84f ? 0.84f / peak : gain;
    sample[0] *= scale;
    sample[1] *= scale;
}

void AGMixerNoiseInit(AGMixerNoise *state, double sampleRate) {
    memset(state, 0, sizeof(*state));
    state->lowStep = response(sampleRate, 0.00072);
    state->upperStep = response(sampleRate, 0.000056);
    state->envelopeAttack = response(sampleRate, 0.003);
    state->envelopeRelease = response(sampleRate, 0.055);
    state->floorRise = response(sampleRate, 2.5);
    state->floorFall = response(sampleRate, 0.45);
    state->gainAttack = response(sampleRate, 0.006);
    state->gainRelease = response(sampleRate, 0.13);
    state->mixStep = (float)(1.0 / (sampleRate * 0.015));
    for (int band = 0; band < 3; band++) {
        state->floor[band] = 0.001f;
        state->gain[band] = 1.0f;
    }
}

void AGMixerNoiseFrame(AGMixerNoise *state, float strength, float sample[2]) {
    strength = fminf(1, fmaxf(0, strength));
    if (!strength && state->mix == 0) return;
    float bands[3][2];
    for (int channel = 0; channel < 2; channel++) {
        const float dry = sample[channel];
        state->low[channel] += state->lowStep * (dry - state->low[channel]);
        state->upper[channel] += state->upperStep * (dry - state->upper[channel]);
        bands[0][channel] = state->low[channel];
        bands[1][channel] = state->upper[channel] - state->low[channel];
        bands[2][channel] = dry - state->upper[channel];
    }

    float filtered[2] = {0, 0};
    float foreground = 0;
    for (int band = 0; band < 3; band++) {
        const float amplitude = fmaxf(fabsf(bands[band][0]), fabsf(bands[band][1]));
        const float level = state->level[band];
        const float floor = state->floor[band];
        const float detector = amplitude > level ? state->envelopeAttack : state->envelopeRelease;
        state->level[band] += detector * (amplitude - level);
        // Limit the learned floor so sustained foreground speech cannot train the gate shut.
        const float estimate = fminf(level, 0.014f);
        const float learning = estimate > floor ? state->floorRise : state->floorFall;
        state->floor[band] += learning * (estimate - floor);
        const float ratio = state->level[band] / fmaxf(state->floor[band], 0.00055f);
        const float progress = fmaxf(0, fminf(1, (ratio - 1.4f) / 2.4f));
        foreground = fmaxf(foreground, progress * state->level[band]);
        const float target = 0.20f + 0.80f * progress * progress;
        const float coefficient = target > state->gain[band] ? state->gainAttack : state->gainRelease;
        state->gain[band] += coefficient * (target - state->gain[band]);
        for (int channel = 0; channel < 2; channel++) {
            filtered[channel] += state->gain[band] * bands[band][channel];
        }
    }
    state->mix = state->mix < strength ? fminf(strength, state->mix + state->mixStep)
                                      : fmaxf(strength, state->mix - state->mixStep);
    for (int channel = 0; channel < 2; channel++) {
        sample[channel] += state->mix * (filtered[channel] - sample[channel]);
    }
    // Linked gain lifts foreground above the learned noise floor. Fade with the
    // filter mix and use one peak cap so the stereo balance stays constant.
    if (state->mix > 0) {
        const float speech = fminf(1, fmaxf(0, (foreground - 0.004f) / 0.012f));
        const float makeup = 1 + state->mix * speech;
        const float peak = fmaxf(fabsf(sample[0]), fabsf(sample[1]));
        const float scale = peak * makeup > 0.9f ? 0.9f / peak : makeup;
        sample[0] *= scale;
        sample[1] *= scale;
    }
}
