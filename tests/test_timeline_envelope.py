"""Check actual PCM peaks and source clock offsets for the editor waveform."""

from io import BytesIO
from struct import pack
from unittest import TestCase
import wave

from voice_studio.audio.timeline_envelope import MAX_BINS, measure_envelope


class TimelineEnvelopeTests(TestCase):
    def test_peaks_cover_silence_and_both_pcm_polarities(self):
        """Each bin measures the loudest sample, including negative clipping."""
        pcm = pack("<300h", *([0] * 100 + [-32768] * 100 + [16384] * 100))
        with wave.open(self.wav(pcm), "rb") as audio:
            envelope = measure_envelope(audio, 740)
        self.assertEqual(envelope, {"startMs": 740, "durationMs": 75, "peaks": [0, 255, 128]})

    def test_bin_count_and_stereo_fallback(self):
        """Long clips stay bounded and unexpected channel layouts are skipped."""
        with wave.open(self.wav(b"\x00" * 4_000_000), "rb") as audio:
            envelope = measure_envelope(audio, 0)
        self.assertEqual(len(envelope["peaks"]), MAX_BINS)
        self.assertFalse(any(envelope["peaks"]))
        with wave.open(self.wav(b"\x00" * 400, channels=2), "rb") as audio:
            self.assertIsNone(measure_envelope(audio, 0))

    @staticmethod
    def wav(pcm, *, channels=1):
        """Build an in-memory 16-bit WAV that can be reopened for the test."""
        data = BytesIO()
        with wave.open(data, "wb") as audio:
            audio.setparams((channels, 2, 4000, 0, "NONE", "not compressed"))
            audio.writeframes(pcm)
        data.seek(0)
        return data
