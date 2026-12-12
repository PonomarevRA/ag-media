"""Measure echo removal and near-end preservation without capturing a real device."""

from importlib.util import find_spec
from unittest import TestCase, skipUnless


@skipUnless(find_spec("numpy"), "optional Studio isolation runtime")
class CaptureEchoTests(TestCase):
    """Use independent, seeded, coloured noise signals with known sample clocks."""

    def setUp(self):
        """Keep NumPy out of the base Studio environment."""
        import numpy as np
        from voice_studio.audio.capture_echo import cancel_echo

        self.cancel = cancel_echo
        self.np = np
        random = np.random.default_rng(2026)
        self.ref = np.convolve(random.normal(0, 3000, 64000), [.4, 1, .4], mode="same")
        self.voice = np.convolve(random.normal(0, 1200, 64000), [.4, 1, .4], mode="same")

    def pcm(self, samples):
        """Serialize mono samples with the actual capture quantization."""
        return self.np.rint(samples).clip(-32768, 32767).astype("<i2").tobytes()

    def delayed(self, lag):
        """Build a causal copy without wrapping samples across block boundaries."""
        return self.np.pad(self.ref, (lag, 0))[:len(self.ref)]

    def check_reduction(self, echo, near, minimum_db):
        """Measure residual against the known near-end signal, penalizing lost speech too."""
        samples = self.pcm(echo + near)
        cleaned = self.cancel(samples, self.pcm(self.ref))
        self.assertEqual(len(cleaned), len(samples))
        result = self.np.frombuffer(cleaned, dtype="<i2").astype(float)
        error = self.np.mean((result - near) ** 2)
        self.assertLess(error, self.np.mean(echo ** 2) * 10 ** (-minimum_db / 10))
        return result

    def test_signed_lag_and_simultaneous_voice(self):
        """Recover the near-end signal at both polarities, including the unpaired prefix."""
        for lag, gain in [(0, .4), (1047, -.35), (4500, .4)]:
            with self.subTest(lag=lag):
                result = self.check_reduction(self.delayed(lag) * gain, self.voice, 24)
                self.assertEqual(self.pcm(result[:lag]), self.pcm(self.voice[:lag]))

    def test_secondary_room_reflection(self):
        """Suppress two delayed paths while preserving simultaneous independent speech."""
        echo = self.delayed(137) * .4 + self.delayed(308) * .15
        self.check_reduction(echo, self.voice, 22)

    def test_adapts_when_speaker_volume_changes(self):
        """A fixed gain for the whole window would leave both halves contaminated."""
        echo = self.delayed(768)
        echo[:32000] *= .55
        echo[32000:] *= .12
        self.check_reduction(echo, 0, 28)

    def test_silence_unrelated_noncausal_and_out_of_range_are_untouched(self):
        """No subtraction without evidence of a stable, physically plausible path."""
        np = self.np
        mic = self.pcm(self.voice)
        ref = self.pcm(self.ref)
        for signal, reference in [
            (mic, bytes(len(ref))), (bytes(len(mic)), ref), (mic, ref),
            (self.pcm(self.delayed(6000)), ref), (self.pcm(np.roll(self.ref, -640)), ref),
            (mic, ref[:-2]), (mic[:800], ref[:800]), (mic[:9999], ref[:9999]),
        ]:
            self.assertIs(self.cancel(signal, reference), signal)

    def test_shared_buzz_and_single_click_are_insufficient(self):
        """Reject periodic or isolated matches even when their correlation is strong."""
        np = self.np
        buzz = np.tile([300, 600, 300, -300, -600, -300], 8000)
        click = np.zeros(64000)
        click[6400] = 10000
        for signal in [buzz, click]:
            raw = self.pcm(signal)
            self.assertIs(self.cancel(raw, raw), raw)
