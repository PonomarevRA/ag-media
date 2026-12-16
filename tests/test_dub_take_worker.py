"""Exercise spectral and sample-clock checks without requiring installed ML weights."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
import wave


@skipUnless(find_spec("numpy"), "The optional synthesis worker needs NumPy")
class TakeWorkerTests(TestCase):
    def test_profile_is_level_invariant_and_frequency_sensitive(self):
        """Suppress global gain differences while distinguishing different timbres."""
        import numpy as np
        from voice_studio.workers.dub_take_worker import RATE, bands

        clock = np.arange(RATE) / RATE
        voice = np.sin(2 * np.pi * 240 * clock)
        other = np.sin(2 * np.pi * 900 * clock)
        np.testing.assert_allclose(bands(voice), bands(voice * .35), atol=1e-4)
        self.assertGreater(np.mean(np.abs(bands(voice) - bands(other))), 1)
        with self.assertRaises(ValueError):
            bands(np.zeros(RATE))

    def test_reference_range_and_rate(self):
        """Extract only the requested half-open cue and reject wrong-rate inputs."""
        from voice_studio.workers.dub_take_worker import RATE, source_pcm

        path = Path(self.enterContext(TemporaryDirectory())) / "reference.wav"
        for rate in (RATE, 16000):
            with wave.open(str(path), "wb") as stream:
                stream.setparams((1, 2, rate, 0, "NONE", "not compressed"))
                stream.writeframes(bytes(48) + bytes([1, 2]) * 24 + bytes(48))
            if rate == RATE:
                self.assertEqual(source_pcm(path, 1, 2), bytes([1, 2]) * 24)
            else:
                with self.assertRaises(ValueError):
                    source_pcm(path, 1, 2)
