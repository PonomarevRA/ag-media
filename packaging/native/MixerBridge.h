#ifndef AG_MEDIA_MIXER_BRIDGE_H
#define AG_MEDIA_MIXER_BRIDGE_H

#include <CoreAudio/CoreAudio.h>
#include <stdbool.h>
#include <stdint.h>

typedef struct AGMixerRoute AGMixerRoute;

/// Start a stereo playback route from the first two capture channels (mono is duplicated).
AGMixerRoute *AGMixerStart(AudioDeviceID source, AudioDeviceID sink, float suppressNoise, OSStatus *status);
/// Select the initial mode before the first render callback can run.
AGMixerRoute *AGMixerStartIsolated(AudioDeviceID source, AudioDeviceID sink, float suppressNoise,
                                  bool isolate, bool voiceOutput, OSStatus *status);
/// Apply the new setting on the render thread at the next block.
void AGMixerSetSuppression(AGMixerRoute *route, float strength);
/// Switch at the next callback. Isolation plays only worker output, including silence on underrun.
void AGMixerSetIsolation(AGMixerRoute *route, bool enabled);
/// Pull pre-DSP mono 16 kHz PCM16. Use one serialized worker per route, stopped before AGMixerStop.
/// Discard in-flight results across mode changes. Start each session with a successful input read.
uint32_t AGMixerReadIsolation(AGMixerRoute *route, int16_t *dst, uint32_t capacity);
/// Queue isolated mono 16 kHz PCM16 for the sink. Returns the accepted sample count.
uint32_t AGMixerWriteIsolation(AGMixerRoute *route, const int16_t *src, uint32_t count);
/// Read this sink's actual mono 16 kHz playback, even in bypass. Pass NULL, 0 to discard backlog.
uint32_t AGMixerReadReference(AGMixerRoute *route, int16_t *dst, uint32_t capacity);
/// Peak of the last rendered block in linear amplitude.
float AGMixerPeak(AGMixerRoute *route);
/// Stop both callbacks before freeing route memory.
void AGMixerStop(AGMixerRoute *route);

#endif
