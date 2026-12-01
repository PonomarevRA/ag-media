"""Regressions for phrase contour placement and fallback on the existing dub clock."""

from array import array
from math import pi, sin
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from voice_studio.synthesis.dub_phrase_prosody import match_blocks, render_phrase_prosody
from voice_studio.synthesis.expressive_dub import speech_level
from voice_studio.synthesis.prosody_alignment import RATE, read_pcm, write_pcm


def tone(duration_ms, amplitude):
    """Produce portable PCM with a known sustained level."""
    count = duration_ms * RATE // 1000
    samples = array("h", (round(amplitude * sin(2 * pi * 170 * i / RATE)) for i in range(count)))
    if sys.byteorder != "little":
        samples.byteswap()
    return samples.tobytes()


class DubPhraseProsodyTests(TestCase):
    def test_matching_pauses_keep_gap_and_transfer_louder_start(self):
        gap = bytes(160 * 48)
        source = tone(660, 9500) + gap + tone(660, 3500)
        dub = tone(660, 6500) + gap + tone(660, 6500)
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            matches, mode = match_blocks(source, dub, folder)
            self.assertEqual(len(matches), 2)
            self.assertEqual(mode, "matched-pauses")
            original, candidate = folder / "source.wav", folder / "dub.wav"
            output, dynamics = folder / "output.wav", folder / "dynamics.wav"
            context = tone(100, 2000)
            write_pcm(original, context + source + context)
            write_pcm(candidate, context + dub + context)
            cues = [{"startMs": 100, "sourceSpeechStartMs": 100, "sourceSpeechEndMs": 1580,
                     "renderedStartMs": 100, "renderedEndMs": 1580}]
            with patch("voice_studio.synthesis.dub_phrase_prosody.pitch_candidate", side_effect=subprocess.TimeoutExpired("ffmpeg", 3)):
                rows = render_phrase_prosody(original, candidate, cues, output, dynamics_output=dynamics)
            self.assertEqual(rows[0]["match"], "matched-pauses")
            self.assertEqual(rows[0]["status"], "applied")
            signal = read_pcm(output)
            self.assertEqual(signal, read_pcm(dynamics))
            self.assertEqual(len(signal), len(dub) + 2 * len(context))
            self.assertEqual(signal[:len(context)], context)
            self.assertEqual(signal[-len(context):], context)
            self.assertEqual(signal[760 * 48:920 * 48], gap)
            loud = speech_level(signal[150 * 48:680 * 48])
            quiet = speech_level(signal[950 * 48:1500 * 48])
            self.assertGreater(loud - quiet, 4.)

    def test_different_pause_counts_fall_back_to_whole_cue(self):
        source = tone(640, 9500) + bytes(180 * 48) + tone(640, 3500)
        dry = tone(1460, 6500)
        with TemporaryDirectory() as temp:
            matches, mode = match_blocks(source, dry, Path(temp))
        self.assertEqual(mode, "whole-cue")
        self.assertEqual(matches, [((0, len(source) // 2), (0, len(dry) // 2))])
