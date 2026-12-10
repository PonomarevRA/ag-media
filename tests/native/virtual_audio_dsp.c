#include "MixerDSP.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>

int main(void) {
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
