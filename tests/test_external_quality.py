"""Exercise signal checks without a provider, audio device, or model weights."""

import json
from pathlib import Path
from struct import iter_unpack, pack, unpack_from
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import wave

from voice_studio.synthesis.external_quality import join_phrases, prepare_take


class ExternalQualityTests(TestCase):
    def setUp(self):
        """Use a fresh working file for every test."""
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "take.wav"

    def write(self, pcm, channels=1):
        """Write 16 kHz PCM16 using little-endian fixture bytes."""
        with wave.open(str(self.path), "wb") as target:
            target.setparams((channels, 2, 16000, 0, "NONE", "not compressed"))
            target.writeframes(pcm)

    def read(self):
        """Return the entire frame payload for exact comparisons."""
        with wave.open(str(self.path), "rb") as source:
            return source.readframes(source.getnframes())

    def test_inactive_and_damaged_inputs(self):
        """Reject silence, truncation and sustained clipping without altering the input."""
        for data in (b"", bytes(3200), pack("<hh", 32767, -32768) * 800):
            self.write(data)
            original = self.path.read_bytes()
            with self.assertRaises(ValueError):
                prepare_take(self.path)
            self.assertEqual(self.path.read_bytes(), original)
        self.write(pack("<hh", 4400, -4400) * 800)
        for malformed in (self.path.read_bytes()[:-1], b"not a wave", b""):
            self.path.write_bytes(malformed)
            with self.assertRaises(ValueError):
                prepare_take(self.path)

    def test_normal_unchanged(self):
        """Normal speech-level audio and short bookend silences remain byte-identical."""
        pad = bytes(3200)
        self.write(pad + pack("<hh", 4800, -4800) * 3200 + pad)
        original = self.path.read_bytes()
        report = prepare_take(self.path)
        self.assertEqual(report["before"], report["after"])
        self.assertEqual(report["warnings"], [])
        self.assertEqual(original, self.path.read_bytes())
        json.dumps(report, allow_nan=False)

    def test_stereo_quiet_and_internal_pause(self):
        """Opposite phases must not cancel. Gain must preserve their ratio and intervening pause."""
        tone = pack("<hhhh", 300, -300, -150, 150) * 800
        pad = bytes(16000 * 4)
        self.write(pad + tone + pad + tone + pad, channels=2)
        report = prepare_take(self.path)
        self.assertEqual(report["warnings"], ["quiet"])
        self.assertEqual(report["gainDb"], 6)
        self.assertEqual(report["trimStartMs"], 880)
        self.assertEqual(report["trimEndMs"], 820)
        self.assertEqual(report["after"]["channels"], 2)
        self.assertEqual(report["after"]["durationMs"], 1500)
        self.assertAlmostEqual(report["after"]["activeRmsDbfs"] - report["before"]["activeRmsDbfs"], 6, delta=.05)
        pcm = self.read()
        self.assertEqual(unpack_from("<hhhh", pcm, 1920 * 4), (599, -599, -299, 299))
        self.assertEqual(pcm[3520 * 4:19520 * 4], pad)

    def test_sparse_peak_limits_gain(self):
        """A transient must never be driven into clipping by quiet voice gain."""
        self.write(pack("<h", 24000) + pack("<hh", 120, -120) * 8000)
        report = prepare_take(self.path)
        self.assertTrue(0 < report["gainDb"] < 6)
        self.assertAlmostEqual(report["after"]["peakDbfs"], -2, delta=.01)
        self.assertEqual(report["after"]["clippedFraction"], 0)

    def test_rare_clipping_warns(self):
        """Occasional full-scale samples warrant review without rejecting the take."""
        self.write(pack("<h", -32768) + pack("<hh", 4800, -4800) * 3200)
        self.assertEqual(prepare_take(self.path)["warnings"], ["clipping"])

    def test_failed_replace_preserves_working_take(self):
        """An interrupted update must leave valid PCM and no temporary files."""
        self.write(bytes(32000) + pack("<hh", 4200, -4200) * 2000)
        initial = self.path.read_bytes()
        with patch.object(Path, "replace", side_effect=OSError("interrupted")):
            with self.assertRaises(OSError):
                prepare_take(self.path)
        self.assertEqual(self.path.read_bytes(), initial)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def join(self, chunks, *, preserve_padding=False):
        """Join sample-exact normalized mono fixtures with rests in milliseconds."""
        parts = []
        for index, (pcm, pause_ms) in enumerate(chunks):
            part = self.path.with_name(f"part-{index}.wav")
            with wave.open(str(part), "wb") as track:
                track.setparams((1, 2, 24000, 0, "NONE", ""))
                track.writeframes(pcm)
            parts.append((part, pause_ms))
        join_phrases(parts, self.path, preserve_padding=preserve_padding)
        return self.read()

    def test_sharp_seam_with_and_without_rest(self):
        """Compare worst adjacent jump to the hard cut, checking duration and unmodified body."""
        def jump(raw):
            """Measure the largest single-sample step in signed PCM units."""
            values = [value for value, in iter_unpack("<h", raw)]
            return max(abs(b - a) for a, b in zip(values, values[1:]))

        left = pack("<h", 12000) * 10000
        right = pack("<h", -10000) * 2400
        for pause in (0, 170):
            silence = bytes(pause * 48)
            before = left + silence + right
            after = self.join([(left, pause), (right, 0)])
            self.assertEqual(len(after), len(before))
            self.assertEqual(after[:len(left)-144], left[:-144])
            self.assertEqual(after[-len(right)+144:], right[144:])
            self.assertEqual(after[len(left)-2:len(left)+len(silence)+2], bytes(4 + len(silence)))
            self.assertLess(jump(after), jump(before) / 30)

    def test_continuous_seam_and_faint_onsets_are_untouched(self):
        """Keep a continuous waveform and quiet consonants sample-exact."""
        left = pack("<h", 3000) * 2400
        right = pack("<h", 2990) * 2400
        self.assertEqual(self.join([(left, 0), (right, 0)]), left + right)
        ramp = pack("<hhhh", 3000, 3600, 4200, 4800)
        self.assertEqual(self.join([(left + ramp[:4], 0), (ramp[4:] + right, 0)]), left + ramp + right)
        soft = pack("<hh", 80, -80) * 240
        actual = self.join([(left + soft, 250), (soft + right, 0)])
        self.assertEqual(actual, left + soft + bytes(250 * 48) + soft + right)

    def test_native_padding_and_provider_rest_budget(self):
        """Keep internal pauses and avoid boosting quiet samples during concatenation."""
        pad = bytes(200 * 48)
        tone = pack("<h", 250) * 2400
        phrase = pad + tone + pad + tone + pad
        parts = [(phrase, 150), (phrase, 100)]
        native = self.join(parts, preserve_padding=True)
        self.assertEqual(native, phrase + bytes(150 * 48) + phrase + bytes(100 * 48))
        external = self.join(parts)
        self.assertEqual(external, phrase[:-len(pad)] + bytes(150 * 48) + phrase[len(pad):])

    def test_short_middle_cue_cannot_have_overlapping_fades(self):
        """A two-millisecond cue retains full strength in the middle."""
        tone = pack("<h", 4000) * 48
        actual = self.join([(tone, 30), (tone, 30), (tone, 0)])
        self.assertEqual(len(actual), 3 * len(tone) + 60 * 48)
        middle = len(tone) + 30 * 48
        self.assertEqual(unpack_from("<hh", actual, middle + 46), (4000, 4000))
