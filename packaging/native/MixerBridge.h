#ifndef AG_MEDIA_MIXER_BRIDGE_H
#define AG_MEDIA_MIXER_BRIDGE_H

#include <CoreAudio/CoreAudio.h>
#include <stdbool.h>

typedef struct AGMixerRoute AGMixerRoute;

/// Start a stereo playback route from the first two capture channels (mono is duplicated).
AGMixerRoute *AGMixerStart(AudioDeviceID source, AudioDeviceID sink, bool suppressNoise, OSStatus *status);
/// Apply the new setting on the render thread at the next block.
void AGMixerSetSuppression(AGMixerRoute *route, bool enabled);
/// Peak of the last rendered block in linear amplitude.
float AGMixerPeak(AGMixerRoute *route);
/// Stop both callbacks before freeing route memory.
void AGMixerStop(AGMixerRoute *route);

#endif
