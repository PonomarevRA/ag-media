"""Exercise the actual offline soundtrack blend on the video clock."""

from array import array
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import wave

from voice_studio.synthesis.dub_background import BACKGROUND_WAV, RATE, prepare_dub_bed


@unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is required to render the mix")
class DubBackgroundPreservationTests(unittest.TestCase):
    """Compare source, separated and transitional stereo samples at exact timestamps."""

    def setUp(self):
        """Build distinguishable, exactly representable stereo inputs."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.original = (0.5, 0.25)
        self.separated = (-0.25, 0.125)
        self.duration = 5_000
        for name, frame in (("background-input.wav", self.original), (BACKGROUND_WAV, self.separated)):
            with wave.open(str(self.folder / name), "wb") as audio:
                audio.setparams((2, 2, RATE, 0, "NONE", "not compressed"))
                pcm = struct.pack("<hh", *(round(value * 32768) for value in frame))
                audio.writeframes(pcm * (self.duration * RATE // 1000))

    def render(self, cues, mode="cue-windows"):
        """Read the rendered stereo bed as native float pairs."""
        path, report = prepare_dub_bed(self.folder, cues, self.duration, mode=mode)
        raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path),
                                       "-f", "f32le", "-c:a", "pcm_f32le", "-"])
        samples = array("f", raw)
        if sys.byteorder != "little":
            samples.byteswap()
        self.assertEqual(len(samples), 2 * self.duration * RATE // 1000)
        self.assertEqual(report["sourceFrames"] + report["separatedFrames"] +
                         report["transitionFrames"], len(samples) // 2)
        return samples, report

    def frame(self, samples, ms):
        """Return the channels at the sample corresponding to the specified milliseconds."""
        position = 2 * (ms * RATE // 1000)
        return tuple(samples[position:position + 2])

    def test_preserves_both_original_channels_between_cues(self):
        """Crossfade only around the replaced speech, preserving ambience in both channels."""
        samples, report = self.render([{"startMs": 1_000, "endMs": 2_000}])
        self.assertEqual(report["outsideDialogue"], "original")
        self.assertEqual(self.frame(samples, 700), self.original)
        self.assertEqual(self.frame(samples, 1_500), self.separated)
        self.assertEqual(self.frame(samples, 2_400), self.original)
        attack = self.frame(samples, 820)
        release = self.frame(samples, 2_260)
        for value in (attack, release):
            for original, separated, blended in zip(self.original, self.separated, value, strict=True):
                self.assertLess(min(original, separated), blended)
                self.assertLess(blended, max(original, separated))
        self.assertFalse((self.folder / "dub-bed-weights.f32").exists())

    def test_merges_close_windows_and_keeps_dialogue_at_file_edges_replaced(self):
        """Nearby speech windows share one bed, including at the first and last samples."""
        samples, _ = self.render([{"startMs": 0, "endMs": 2_000},
                                  {"startMs": 2_700, "endMs": 5_000}])
        self.assertEqual(self.frame(samples, 0), self.separated)
        self.assertEqual(self.frame(samples, 2_390), self.separated)
        self.assertEqual(self.frame(samples, 4_999), self.separated)

    def test_reopens_only_a_protected_quiet_pocket(self):
        """An isolated quiet pocket restores the original while active residual stays covered."""
        reference = self.folder / "reference-dialogue.wav"
        with wave.open(str(reference), "wb") as audio:
            audio.setparams((1, 2, 24_000, 0, "NONE", "not compressed"))
            signal = struct.pack("<h", 10_000)
            silence = b"\0\0"
            audio.writeframes(signal * 48_000 + silence * 24_000 + signal * 48_000)
        cues = [{"startMs": 1_000, "endMs": 4_000}]
        fixed, _ = self.render(cues)
        adapted, report = self.render(cues, "speech-windows")
        self.assertEqual(report["reopenedPauses"], 1)
        self.assertEqual(self.frame(fixed, 2_500), self.separated)
        self.assertEqual(self.frame(adapted, 2_500), self.original)
        self.assertEqual(self.frame(adapted, 2_100), self.separated)
        self.assertEqual(self.frame(adapted, 2_900), self.separated)

    def test_speech_windows_keep_a_clear_intercue_gap(self):
        """Narrow guards improve between-cue ambience even without a measurable internal pause."""
        reference = self.folder / "reference-dialogue.wav"
        with wave.open(str(reference), "wb") as audio:
            audio.setparams((1, 2, 24_000, 0, "NONE", "not compressed"))
            audio.writeframes(struct.pack("<h", 10_000) * 120_000)
        cues = [{"startMs": 1_000, "endMs": 2_000}, {"startMs": 2_400, "endMs": 3_400}]
        fixed, _ = self.render(cues)
        adapted, report = self.render(cues, "speech-windows")
        self.assertEqual(report["reopenedPauses"], 0)
        self.assertEqual(self.frame(fixed, 2_200), self.separated)
        self.assertEqual(self.frame(adapted, 2_200), self.original)
        self.assertEqual(self.frame(adapted, 1_999), self.separated)
        self.assertEqual(self.frame(adapted, 2_400), self.separated)

    def test_replacement_provider_without_aligned_original_keeps_its_bed(self):
        """An alternate model supplying only a separated bed retains its contract."""
        (self.folder / "background-input.wav").unlink()
        path, report = prepare_dub_bed(self.folder, [], self.duration)
        self.assertEqual(path, self.folder / BACKGROUND_WAV)
        self.assertEqual(report["mode"], "separated")
