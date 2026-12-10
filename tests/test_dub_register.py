"""Protect pitch register correction and the separated voice-prompt contract."""

from array import array
from math import pi, sin
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from voice_studio.synthesis.dub_register import Register, measured_register, register_commands
from voice_studio.synthesis.dub_voice_profiles import render_voice_profiles, reference_report
from voice_studio.synthesis.expressive_dub import pitch_candidate
from voice_studio.synthesis.prosody_alignment import RATE, read_pcm, write_pcm


def phrase(frequencies):
    """Create half-second vocal test regions with known instantaneous frequencies."""
    samples = array("h")
    for frequency in frequencies:
        samples.extend(round(7200 * sin(2 * pi * index * frequency / RATE)) for index in range(RATE // 2))
    if sys.byteorder != "little":
        samples.byteswap()
    return samples.tobytes()


class RegisterTests(TestCase):
    def test_bed_with_same_periodicity_withholds_pitch(self):
        """A shared backing note must not be mistaken for the actor's register."""
        speech = phrase((145, 151, 165, 145))
        self.assertIsNotNone(measured_register(speech))
        self.assertIsNone(measured_register(speech, speech))

    def test_sparse_source_can_shift_the_centre_without_forcing_range(self):
        """The comparison may use a centre estimate without trusting the phrase-wide span."""
        candidate = Register(91., 4., ((.1, 89.), (.2, 93.)), True)
        _, original_max = register_commands(Register(90., 10., (), False), candidate, .3)
        _, reliable_max = register_commands(Register(90., 10., (), True), candidate, .3)
        self.assertAlmostEqual(original_max, 1.)
        self.assertGreater(reliable_max, original_max)

    def test_fallback_measures_a_closer_register_on_the_existing_clock(self):
        """Verify rendered pitch after the actual filter and keep the input length."""
        source = phrase((163, 180, 160, 171, 191, 178))
        dry = phrase((192, 204, 196, 193, 204, 201))
        with TemporaryDirectory() as temporary, patch(
                "voice_studio.synthesis.expressive_dub.transfer_intonation",
                return_value={"status": "skipped", "reason": "insufficient reliable F0 evidence"}):
            if not shutil.which("ffmpeg"):
                self.skipTest("FFmpeg is unavailable")
            filters = subprocess.check_output(["ffmpeg", "-filters"], stderr=subprocess.DEVNULL)
            if b"rubberband" not in filters:
                self.skipTest("FFmpeg rubberband is unavailable")
            pcm, report = pitch_candidate(source, dry, Path(temporary), background=bytes(len(source)))
        self.assertEqual(report["status"], "applied", report)
        self.assertEqual(len(pcm), len(dry))
        self.assertLess(report["afterRegister"]["medianF0Hz"], report["beforeRegister"]["medianF0Hz"])


class CleanVoicePromptTests(TestCase):
    def test_single_reference_and_pair_retry_both_use_the_dialogue_stem(self):
        """A single witness or retry must never send the unseparated mix to Qwen."""
        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            original, stem = phrase((110, 110, 110, 110)), phrase((172, 172, 172, 172))
            original_path = folder / "original.wav"
            write_pcm(original_path, original)
            one = {"startMs": 0, "endMs": 1000, "speaker": 1, "sourceText": "первая фраза", "qualityScore": .8}
            two = {"startMs": 1000, "endMs": 2000, "speaker": 1, "sourceText": "вторая фраза", "qualityScore": .4}

            def separate(_original, _bed, output, _offset):
                """Substitute an independently identifiable dialogue track."""
                write_pcm(output, stem)

            module = "voice_studio.synthesis.dub_voice_profiles"
            with patch(f"{module}.isolate_reference_audio", side_effect=separate), patch(
                    f"{module}.collect_embeddings", return_value={0: [1., 0.], 1000: [1., 0.]}):
                single = render_voice_profiles(original_path, folder / "bed.wav", [one], 0, folder)
                self.assertEqual(read_pcm(single[1]["path"]), stem[:RATE * 2])
                pair = render_voice_profiles(original_path, folder / "bed.wav", [one, two], 0, folder)
                self.assertEqual(reference_report(pair)[1]["sourceAudio"], "separated-dialogue")
                self.assertEqual(read_pcm(pair[1]["fallback"]["path"]), stem[:RATE * 2])
