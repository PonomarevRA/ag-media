"""Check the spectral raster against tones at known times and frequencies."""

from array import array
from base64 import b64decode
from math import sin, tau
from pathlib import Path
from shutil import which
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
import wave

from voice_studio.audio.timeline_spectrogram import measure_spectrogram


class TimelineSpectrogramTests(TestCase):
    @skipUnless(which("ffmpeg"), "FFmpeg is unavailable")
    def test_frequency_changes_follow_source_time(self):
        """A high tone rises above a low tone and silence remains dark."""
        rate = 16_000
        samples = array("h")
        for hz in (420, 0, 3500):
            samples.extend(round(20_000 * sin(tau * hz * n / rate)) for n in range(rate))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "tones.wav"
            with wave.open(str(path), "wb") as audio:
                audio.setparams((1, 2, rate, 0, "NONE", "not compressed"))
                audio.writeframes(samples.tobytes())
            record = measure_spectrogram(path, 875, 3000, rate)
        self.assertIsNotNone(record)
        self.assertEqual((record["startMs"], record["durationMs"], record["maxHz"]), (875, 3000, 8000))
        raster = b64decode(record["pixels"])
        self.assertEqual(len(raster), record["columns"] * record["bands"])
        low, quiet, high = (raster[column::record["columns"]] for column in (20, 60, 100))
        self.assertGreater(low.index(max(low)), high.index(max(high)))
        self.assertLess(max(quiet), min(max(low), max(high)) // 2)
