"""Exercise the actual MOV/AAC boundary without requiring a model or a microphone."""

from array import array
import json
import math
from pathlib import Path
import random
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Barrier, Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from voice_studio.app import capture_archive as archive
from voice_studio.app import screen_capture
from voice_studio.core.analysis_cancel import AnalysisCancelled, analysis_cancellation
from voice_studio.graph.media_graph_ingest import probe_source


def noise(seconds, amplitude):
    """Produce deterministic non-musical 16 kHz PCM for the local encoder."""
    rng = random.Random(amplitude)
    samples = array("h", (rng.randint(-amplitude, amplitude) for _ in range(round(archive.RATE * seconds))))
    if sys.byteorder != "little":
        samples.byteswap()
    return samples.tobytes()


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg unavailable")
class ArchiveTests(unittest.TestCase):
    """Check that isolation cannot move timestamps or change the original recording."""

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.movie = self.root / "screen.mov"
        self.scratch = self.root / "scratch"
        self.scratch.mkdir()
        self.output = self.scratch / "clean.m4a"

    def record(self, *channels):
        """Mux separate PCM streams, each with its own start offset."""
        args = ["ffmpeg", "-nostdin", "-v", "error"]
        for index, (offset, pcm) in enumerate(channels):
            path = self.root / f"{index}.pcm"
            path.write_bytes(pcm)
            args.extend(["-itsoffset", str(offset), "-f", "s16le", "-ar", "16000", "-ac", "1", "-i", path])
        for index in range(len(channels)):
            args.extend(["-map", f"{index}:a"])
        subprocess.run([*args, "-c:a", "pcm_s16le", self.movie], check=True, timeout=10)

    def export(self, sources, process):
        """Replace only the model boundary and leave timing and encoding intact."""
        worker = SimpleNamespace(isolate_block=process)
        with patch.dict(sys.modules, {"voice_studio.app.capture_isolation": worker}):
            return archive.write_isolated_audio(self.movie, sources, self.scratch)

    def durations(self):
        """Read all final audio durations in stream order."""
        data = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "a",
                                        "-show_entries", "stream=duration", "-of", "json", self.output], timeout=10)
        return [float(track["duration"]) for track in json.loads(data)["streams"]]

    def test_reference_is_original_and_source_tails_are_independent(self):
        """The microphone gets raw system PCM even when isolation mutes the system output."""
        system = noise(4.125, 4800)
        mic = noise(5, 9300)
        self.record((0.125, system), (0.5, mic))
        original = self.movie.read_bytes()
        calls = {"capture": [], "archive_mic": []}
        pair = Barrier(2, timeout=5)

        def isolate(pcm, reference=None, *, lane):
            calls[lane].append((pcm, reference))
            pair.wait()
            if reference is None:
                return bytes(len(pcm)), "mrx"
            return pcm, "unavailable" if len(calls[lane]) == 1 else "strong"

        self.assertTrue(self.export(["system", "microphone"], isolate))
        self.assertEqual(self.movie.read_bytes(), original)
        self.assertEqual([s["trackName"] for s in probe_source(self.output)["streams"]],
                         ["System audio (clean)", "Microphone (clean)"])
        (s0, ref0), (s1, ref1) = calls["capture"]
        (m0, r0), (m1, r1) = calls["archive_mic"]
        aligned = bytes(4000) + system
        self.assertEqual(s0 + s1, aligned)
        self.assertEqual(m0 + m1, bytes(16000) + mic)
        self.assertEqual(r0 + r1, aligned.ljust(176000, b"\0"))
        self.assertEqual((ref0, ref1), (None, None))
        a, b = self.durations()
        self.assertAlmostEqual(a, 4.25, delta=0.024)
        self.assertAlmostEqual(b, 5.5, delta=0.024)

    def test_single_source_keeps_last_short_block(self):
        """A microphone-only run needs no reference and no second audio stream."""
        self.record((0, noise(4.06, 1700)))
        calls = []

        def isolate(pcm, reference=None, *, lane):
            calls.append((len(pcm), reference))
            return pcm, "strong"

        self.assertFalse(self.export(["microphone"], isolate))
        self.assertEqual(calls, [(128000, None), (1920, None)])
        self.assertEqual(probe_source(self.output)["streams"][0]["trackName"], "Microphone (clean)")
        duration, = self.durations()
        self.assertAlmostEqual(duration, 4.06, delta=0.024)

    def test_missing_channel_rejects_entire_export(self):
        """A missing decoder stream must not lead to an incomplete multi-track file."""
        self.record((0, noise(0.25, 3000)))
        with self.assertRaisesRegex(ValueError, "отсутствует"):
            self.export(["system", "microphone"], None)
        self.assertFalse(self.output.exists())

    def test_failed_final_remux_keeps_last_good_copy(self):
        """An interrupted mux can leave some bytes even when FFmpeg reports failure."""
        self.record((0, noise(.2, 1200)), (0, noise(.2, 2300)))
        self.output.write_bytes(b"previous")

        def interrupted(args, *, cwd, timeout):
            """Simulate a short write to the real destination chosen by the archive."""
            (cwd / args[-1]).write_bytes(b"truncated")
            raise ValueError("remux failed")

        with patch.object(archive, "ffmpeg", interrupted), self.assertRaisesRegex(ValueError, "remux failed"):
            self.export(["microphone", "system"], lambda pcm, ref, lane: (pcm, "strong"))
        self.assertEqual(self.output.read_bytes(), b"previous")

    def test_never_publish_partial_audio_after_failure(self):
        """Reject truncated worker output and invalid source metadata before publication."""
        self.record((0, noise(0.25, 3000)))
        with self.assertRaises(ValueError):
            self.export(["system"], lambda pcm, ref, lane: (pcm[:-2], "mrx"))
        self.assertFalse(self.output.exists())
        for bad in (None, [], ["microphone", "microphone"], ["../other"]):
            with self.assertRaises(ValueError):
                self.export(bad, None)
        self.assertFalse(self.output.exists())

    def test_clean_sources_reopen_with_matching_tones(self):
        """Check both source order and actual decoded audio on the non-MRX path."""
        profiles = {"system": ("System audio", 440), "microphone": ("Microphone", 880)}
        for sources in (["system"], ["microphone"], ["system", "microphone"]):
            with self.subTest(sources=sources):
                tracks = []
                for name in sources:
                    freq = profiles[name][1]
                    samples = array("h", (round(5000 * math.sin(math.tau * freq * i / 16000)) for i in range(12000)))
                    if sys.byteorder != "little":
                        samples.byteswap()
                    tracks.append((0, samples.tobytes()))
                self.record(*tracks)
                original = self.movie.read_bytes()
                info = {"cleanup": 1, "sources": sources}
                with patch.object(screen_capture, "recording_paths", return_value=(self.movie, None)), \
                        patch.object(screen_capture, "read_transcript", return_value=info):
                    screen_capture.save_clean_audio(self.root, "test")
                output = self.movie.with_name("clean.m4a")
                rows = probe_source(output)["streams"]
                self.assertEqual(len(rows), len(sources))
                for index, name in enumerate(sources):
                    title, freq = profiles[name]
                    self.assertEqual(rows[index]["trackName"], title + " (clean)")
                    decoded = subprocess.check_output(["ffmpeg", "-v", "error", "-i", output, "-map",
                                                       f"0:a:{index}", "-ar", "16000", "-f", "s16le", "-"], timeout=10)
                    samples = array("h", decoded)
                    if sys.byteorder != "little":
                        samples.byteswap()
                    crossings = sum(samples[i - 1] < 0 <= samples[i] for i in range(1600, 9600))
                    self.assertAlmostEqual(crossings * 2, freq, delta=6)
                self.assertEqual(self.movie.read_bytes(), original)
                self.movie.unlink()
                output.unlink()

    def test_cancel_then_restart(self):
        """A cancellation between processing and publication preserves the last good copy."""
        self.record((0, noise(.4, 2500)))
        self.output.write_bytes(b"old")
        cancel = Event()

        def interrupt(pcm, ref, lane):
            cancel.set()
            return pcm, "strong"

        with analysis_cancellation(cancel), self.assertRaises(AnalysisCancelled):
            self.export(["microphone"], interrupt)
        self.assertEqual(self.output.read_bytes(), b"old")
        self.scratch = self.root / "retry"
        self.scratch.mkdir()
        self.export(["system"], lambda pcm, ref, lane: (pcm, "strong"))
        self.assertEqual(probe_source(self.scratch / "clean.m4a")["streams"][0]["trackName"], "System audio (clean)")
        self.assertEqual(self.output.read_bytes(), b"old")

    def test_fragment_tail_and_next_import(self):
        """A complete prefix is insufficient if a later fragment lost its media payload."""
        source = self.root / "source.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=160x90:rate=25:duration=3",
                        "-c:v", "mpeg4", "-g", "25", "-movflags", "+empty_moov+frag_keyframe", source],
                       check=True, timeout=10)
        data = source.read_bytes()
        last = data.rfind(b"mdat")
        self.assertGreaterEqual(data.count(b"moof"), 2)
        damaged = self.root / "damaged.mp4"
        for cut in (last - 4, last + 30):
            damaged.write_bytes(data[:cut])
            with self.assertRaisesRegex(ValueError, "фрагмент MP4"):
                probe_source(damaged)
            self.assertEqual(probe_source(source)["durationMs"], 3000)
        damaged.write_bytes(data[:data.rfind(b"mfra") - 4])
        self.assertEqual(probe_source(damaged)["durationMs"], 3000)
