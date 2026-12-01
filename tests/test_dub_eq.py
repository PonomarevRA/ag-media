"""Verify classical EQ changes level selectively without changing the media clock."""

from array import array
from math import log10, pi, sin, sqrt
from pathlib import Path
from shutil import which
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from voice_studio.audio.dub_eq import match_loudness, measure_loudness, render_eq
from voice_studio.synthesis.prosody_alignment import RATE, read_pcm, write_pcm


def tone(amplitude, frequency=148):
    """Make one second of portable PCM at the requested frequency."""
    pcm = array("h", (round(amplitude * sin(2 * pi * frequency * i / RATE)) for i in range(RATE)))
    if sys.byteorder != "little":
        pcm.byteswap()
    return pcm.tobytes()


def rms_db(pcm):
    """Measure sustained level in dBFS, away from filter transients."""
    values = array("h", pcm)
    if sys.byteorder != "little":
        values.byteswap()
    power = sum(value * value for value in values) / len(values)
    return 20 * log10(sqrt(power) / 32768)


@skipUnless(which("ffmpeg"), "Requires FFmpeg")
class DubEqualizerTests(TestCase):
    def test_dynamics_reduce_louder_low_band_more_and_hold_clock(self):
        supported = subprocess.check_output(["ffmpeg", "-hide_banner", "-filters"], text=True)
        if "adynamicequalizer" not in supported:
            self.skipTest("FFmpeg dynamic equalizer unavailable")

        with TemporaryDirectory() as temp:
            folder = Path(temp)
            source = folder / "source.wav"
            pcm = tone(600) + bytes(RATE) + tone(9000)
            write_pcm(source, pcm)
            rendered = render_eq(source, folder)
            expected_length = len(pcm)
            dry_gap = slice(RATE // 2, RATE * 2)
            loud_gap = slice(4 * RATE, 5 * RATE)
            for target in rendered.values():
                self.assertEqual(len(read_pcm(target)), expected_length)
            dynamic = read_pcm(rendered["dynamic-eq"])
            quiet_attenuation = rms_db(dynamic[dry_gap]) - rms_db(pcm[dry_gap])
            loud_attenuation = rms_db(dynamic[loud_gap]) - rms_db(pcm[loud_gap])
            self.assertLess(loud_attenuation, quiet_attenuation - 1.)

            output, _ = match_loudness({"baseline": source, **rendered}, folder)
            levels, peaks = zip(*(measure_loudness(path) for path in output.values()))
            self.assertLessEqual(max(levels) - min(levels), .1)
            self.assertLessEqual(max(peaks), -1.49)
            self.assertTrue(all(len(read_pcm(path)) == expected_length for path in output.values()))

    def test_broad_profile_targets_low_mids_instead_of_the_fundamental(self):
        supported = subprocess.check_output(["ffmpeg", "-hide_banner", "-filters"], text=True)
        if "adynamicequalizer" not in supported:
            self.skipTest("FFmpeg dynamic equalizer unavailable")

        with TemporaryDirectory() as temp:
            folder = Path(temp)
            source = folder / "source.wav"
            pcm = tone(4000, 130) + tone(4000, 330)
            write_pcm(source, pcm)
            rendered = render_eq(source, folder, broad_balance=True)
            self.assertEqual(set(rendered), {"spectral-balance", "adaptive-resonance"})
            for path in rendered.values():
                filtered = read_pcm(path)
                self.assertEqual(len(filtered), len(pcm))
                fundamental = rms_db(filtered[RATE // 2: RATE])
                low_mid = rms_db(filtered[3 * RATE: 7 * RATE // 2])
                self.assertLess(low_mid, fundamental - 2.5)
