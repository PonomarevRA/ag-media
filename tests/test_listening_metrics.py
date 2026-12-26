"""Exercise WAV listening summaries against deterministic PCM and broken inputs."""

from math import log10
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import os
import wave

from voice_studio.audio import listening_metrics
from voice_studio.audio.listening_metrics import analyze_wav


class ListeningMetricsTests(TestCase):
    def setUp(self):
        """
        Isolate each file and its cache key in a temporary directory.
        """
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "clip.wav"

    def write_audio(self, pcm, *, channels=1, width=2, rate=8000):
        """
        Write interleaved pcm for the given channels, byte width and rate in Hz.
        """
        with wave.open(str(self.path), "wb") as output:
            output.setparams((channels, width, rate, 0, "NONE", "not compressed"))
            output.writeframes(pcm)

    def test_stereo_peaks_keep_time_and_polarity(self):
        """
        Opposite channels cannot cancel, including inside a split display bin.
        """
        pcm = pack("<hh", 8192, -8192) * 4000 + pack("<hh", 0, -32768) * 4000
        self.write_audio(pcm, channels=2)
        source = self.path.read_bytes()
        result = analyze_wav(self.path)
        self.assertEqual(result["method"], "active-rms")
        self.assertEqual(result["duration"], 1.0)
        self.assertEqual(result["peaks"], [0.25] * 192 + [1.0] * 192)
        self.assertEqual(result["peak"], 1.0)
        self.assertAlmostEqual(result["levelDb"], 10 * log10((0.25**2 + 0.5) / 2))
        self.assertEqual(self.path.read_bytes(), source)

    def test_excludes_pauses_and_preserves_gain_difference(self):
        """
        Equal speech at half amplitude should be 6.02 dB quieter despite pauses.
        """
        self.write_audio(pack("<h", 16384) * 8000)
        loud = analyze_wav(self.path)
        quiet = pack("<h", -8192) * 8000
        self.write_audio(quiet + pack("<h", 100) * 8000 + bytes(32000))
        result = analyze_wav(self.path)
        self.assertAlmostEqual(loud["levelDb"], 20 * log10(0.5))
        self.assertAlmostEqual(loud["levelDb"] - result["levelDb"], 20 * log10(2))
        self.assertEqual(result["peaks"][-192:], [0.0] * 192)

    def test_tail_contributes_its_actual_duration(self):
        """
        One loud frame at the end must not count as a full level window.
        """
        self.write_audio(pack("<h", 8192) * 160 + pack("<h", -32768))
        result = analyze_wav(self.path)
        self.assertAlmostEqual(result["levelDb"], 10 * log10((160 * 0.25**2 + 1) / 161))
        self.assertEqual(result["peaks"][-1], 1.0)

    def test_peaks_follow_uneven_intervals(self):
        """
        Keep isolated peaks at both ends and across a 20 ms window boundary.
        """
        frames = 1001
        pcm = bytearray(frames * 3)
        expected = [0.0] * 384
        for frame, sample in ((0, 1), (159, 257), (160, -66049), (1000, -8388608)):
            pcm[frame * 3:frame * 3 + 3] = sample.to_bytes(3, "little", signed=True)
            index = frame * 384 // frames
            expected[index] = max(expected[index], abs(sample) / 8388608)
        self.write_audio(pcm, width=3)
        self.assertEqual(analyze_wav(self.path)["peaks"], expected)

    def test_all_integer_widths_and_short_clips(self):
        """
        Both unsigned and signed PCM use the same full scale and silence floor.
        """
        for width in (1, 2, 3, 4):
            with self.subTest(width=width):
                silence = b"\x80" if width == 1 else bytes(width)
                self.write_audio(silence * 2, width=width)
                muted = analyze_wav(self.path)
                self.assertIsNone(muted["levelDb"])
                self.assertEqual(muted["peaks"], [0.0] * 384)
                negative_half = bytes(width - 1) + (b"\x40" if width == 1 else b"\xc0")
                self.write_audio(negative_half, width=width)
                measured = analyze_wav(self.path)
                self.assertEqual(measured["peaks"], [0.5] * 384)
                self.assertAlmostEqual(measured["levelDb"], 20 * log10(0.5))

    def test_cache_is_private_and_invalidates_on_replacement(self):
        """
        Repeated reads skip the scan while a same-size replacement gets fresh data.
        """
        self.write_audio(pack("<h", -16384) * 400)
        original = self.path.stat()
        with patch.object(listening_metrics, "_scan", wraps=listening_metrics._scan) as scan:
            first = analyze_wav(self.path)
            first["peaks"].clear()
            first["levelDb"] = None
            second = analyze_wav(self.path)
            self.assertEqual(len(second["peaks"]), 384)
            self.assertIsNotNone(second["levelDb"])
            self.assertEqual(scan.call_count, 1)
            self.path.rename(self.path.with_suffix(".old"))
            self.write_audio(bytes(800))
            os.utime(self.path, ns=(original.st_atime_ns, original.st_mtime_ns))
            self.assertIsNone(analyze_wav(self.path)["levelDb"])
            self.assertEqual(scan.call_count, 2)

    def test_rejects_corrupt_or_unsupported_inputs(self):
        """
        Missing, incomplete, oversized and unsupported sources raise ValueError.
        """
        with self.assertRaises(ValueError):
            analyze_wav(self.path)
        self.write_audio(bytes(800))
        valid = self.path.read_bytes()
        for invalid in (b"", b"not a WAV", valid[:-1], valid[:40] + pack("<I", 799) + valid[44:]):
            with self.subTest(size=len(invalid)), self.assertRaises(ValueError):
                self.path.write_bytes(invalid)
                analyze_wav(self.path)
        for options in ({"channels": 3}, {"rate": 192001}, {"rate": 1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.write_audio(bytes(6000), **options)
                analyze_wav(self.path)
        self.write_audio(b"")
        with self.assertRaises(ValueError):
            analyze_wav(self.path)
