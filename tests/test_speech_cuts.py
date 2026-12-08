"""Protect complete phrases when assembling excerpts for blind comparisons."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import wave

from voice_studio.audio.pauses import quiet_spans
from voice_studio.audio.speech_cuts import plan_excerpts


class SpeechCutTests(TestCase):
    def test_cut_measurement_includes_leading_and_trailing_silence(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "voice.wav"
            with wave.open(str(path), "wb") as audio:
                audio.setparams((1, 2, 1000, 0, "NONE", "not compressed"))
                audio.writeframes(bytes(400) + b"\x00\x20" * 400 + bytes(600))
            self.assertEqual(quiet_spans(path, min_duration_ms=80), [])
            self.assertEqual(quiet_spans(path, min_duration_ms=80, include_edges=True),
                             [{"start": 0.0, "end": .2}, {"start": .6, "end": .9}])

    def test_montage_cannot_start_on_the_last_syllable_after_an_early_cue_edge(self):
        cues = [{"startMs": 422660, "endMs": 432353}, {"startMs": 433060, "endMs": 441730}]
        result = plan_excerpts([(432420, 440000)], cues, 500000)
        self.assertEqual(result, [(422560, 441830)])

    def test_both_tracks_must_be_quiet_outside_the_protected_phrase(self):
        cues = [{"startMs": 1000, "endMs": 2000}]
        source = [(700, 900), (1300, 1480), (2100, 2380)]
        dub = [(760, 910), (1290, 1490), (2160, 2390)]
        result = plan_excerpts([(1440, 1700)], cues, 3000, source_pauses=source, dub_pauses=dub)
        self.assertEqual(result, [(870, 2190)])

    def test_lack_of_shared_silence_expands_to_media_edges(self):
        source, dub = [(100, 500), (2400, 2700)], [(500, 800), (2100, 2400)]
        result = plan_excerpts([(600, 2000)], [], 3000, source_pauses=source, dub_pauses=dub)
        self.assertEqual(result, [(0, 3000)])

    def test_a_shared_pause_can_protect_a_phrase_missing_from_the_transcript(self):
        pauses = [(100, 380), (2500, 2760)]
        result = plan_excerpts([(1750, 2100)], [], 3200, source_pauses=pauses, dub_pauses=pauses)
        self.assertEqual(result, [(350, 2530)])

    def test_overlapping_protection_and_selections_coalesce_on_the_original_clock(self):
        cues = [{"startMs": 1000, "endMs": 1900, "renderedStartMs": 880, "renderedEndMs": 1980},
                {"startMs": 2040, "endMs": 2300, "sourceSpeechStartMs": 2030, "sourceSpeechEndMs": 2380}]
        self.assertEqual(plan_excerpts([(2200, 2600), (500, 1100)], cues, 3000), [(500, 2600)])

    def test_requested_edges_inside_shared_silence_are_retained(self):
        pauses = [(100, 500), (2500, 2850)]
        result = plan_excerpts([(300, 2700)], [{"startMs": 1000, "endMs": 2000}], 3000,
                               source_pauses=pauses, dub_pauses=pauses)
        self.assertEqual(result, [(300, 2700)])

    def test_invalid_boundary_does_not_silently_change_the_requested_selection(self):
        for bounds in [(-1, 400), (200, 200), (1000, 3500), (False, 100)]:
            with self.subTest(bounds=bounds), self.assertRaisesRegex(ValueError, "boundaries"):
                plan_excerpts([bounds], [], 3000)
