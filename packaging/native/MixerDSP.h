#ifndef AG_MEDIA_MIXER_DSP_H
#define AG_MEDIA_MIXER_DSP_H

#include <stdbool.h>

typedef struct {
    float low[2], upper[2], level[3], floor[3], gain[3];
    float lowStep, upperStep, envelopeAttack, envelopeRelease, floorRise, floorFall;
    float gainAttack, gainRelease, mix, mixStep;
} AGMixerNoise;

typedef struct {
    float envelope, attack, release;
} AGMixerVoiceLevel;

/// Initialize a zero-delay level controller for the virtual microphone.
void AGMixerVoiceLevelInit(AGMixerVoiceLevel *state, double sampleRate);
/// Raise quiet speech and apply the same peak cap to both channels.
void AGMixerVoiceLevelFrame(AGMixerVoiceLevel *state, float sample[2]);

/// Initialize one independent linked-stereo multiband downward expander.
void AGMixerNoiseInit(AGMixerNoise *state, double sampleRate);
/// Return dry audio when disabled and crossfade changes to avoid audible clicks.
void AGMixerNoiseFrame(AGMixerNoise *state, float strength, float sample[2]);

#endif
