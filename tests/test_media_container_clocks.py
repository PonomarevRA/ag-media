"""Regression fixtures for clocks, artwork and track selection, with no downloaded models."""

from array import array
from bisect import bisect_right
from contextlib import nullcontext
from fractions import Fraction
from io import BytesIO
import json
from pathlib import Path
from shutil import which
import subprocess
from socket import socketpair
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch
import wave

from voice_studio.core.analysis_cancel import AnalysisCancelled, analysis_cancellation
from voice_studio.graph.media_graph_frame import image_dimensions, render_audio, render_frame
from voice_studio.graph.media_graph_ingest import probe_source
from voice_studio.graph.media_graph_model import MediaGraph
from voice_studio.graph.media_graph_store import describe_track
from voice_studio.graph.media_graph_interval_frames import render_interval_grid
from voice_studio.speech.media_transcript import compatibility_preview
from voice_studio.synthesis.video_dub import source_streams
from voice_studio.vision.video_export import dimensions, export_video


def encode(*args):
    """Create a small local fixture or a sequential RGB reference with a bounded runtime."""
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", *args], check=True, timeout=15)


def sequential_frames(source, folder):
    """Pair every displayed frame with its exact source clock without random seeks."""
    report = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "V:0", "-show_frames",
        "-show_entries", "stream=time_base:frame=best_effort_timestamp", "-of", "json", source,
    ], timeout=10)
    info = json.loads(report)
    tick_ms = Fraction(info["streams"][0]["time_base"]) * 1000
    times = [row["best_effort_timestamp"] * tick_ms for row in info["frames"]]
    encode("-i", source, "-map", "0:V:0", "-filter_threads", "1", "-pix_fmt", "rgb24",
           "-threads:v", "1", "-fps_mode", "passthrough", folder / "ref-%03d.png")
    return times, [path.read_bytes() for path in sorted(folder.glob("ref-*.png"))]


def tone_start(source, start_ms, track=None):
    """Locate a strong tone in a one-second graph excerpt in milliseconds."""
    clip = render_audio(source, start_ms, 1000, track)
    with wave.open(BytesIO(clip)) as wav:
        samples = array("h", wav.readframes(wav.getnframes()))
        rate = wav.getframerate()
    first = next(i for i, sample in enumerate(samples) if abs(sample) > 500)
    return len(samples), first * 1000 / rate


@skipUnless(which("ffmpeg") and which("ffprobe"), "FFmpeg and ffprobe required")
class ContainerClockTests(TestCase):
    def setUp(self):
        """Keep intermediates and media unique to each test."""
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)

    def test_source_seeks_match_sequential_decode(self):
        """Test exact ticks, VFR transitions, fractional future ticks and warm cache hits."""
        variations = [
            ("cfr", "25", [], [200, 160, 120, 80, 41, 40, 39, 0, 40]),
            ("vfr", "25", ["-vf", "select='if(lt(t,1),not(mod(n,5)),1)'"], [199, 200, 201, 999, 1000]),
            ("ntsc", "30000/1001", [], [33, 34, 100, 101, 1000, 1001, 1002]),
        ]
        for name, rate, extra, times in variations:
            with self.subTest(name=name):
                folder = self.root / name
                folder.mkdir()
                source = folder / "source.mp4"
                encode("-f", "lavfi", "-i", f"testsrc2=s=160x90:r={rate}:d=1.4", *extra,
                       "-fps_mode", "vfr", "-c:v", "libx264", "-g", "50", source)
                pts, pictures = sequential_frames(source, folder)
                self.assertEqual(len(pts), len(pictures))
                for t in times:
                    expected = pictures[bisect_right(pts, t) - 1]
                    self.assertTrue(render_frame(source, t, max_side=320) == expected, f"{name} at {t} ms")

    def test_cover_never_becomes_video(self):
        """An attached JPEG is neither an analysis frame nor an exportable video."""
        source = self.root / "cover.m4a"
        encode("-f", "lavfi", "-i", "sine=frequency=440:duration=2", "-f", "lavfi",
               "-i", "color=blue:s=160x160:d=0.04", "-map", "0:a", "-map", "1:v",
               "-c:a", "aac", "-c:v", "mjpeg", "-disposition:v", "attached_pic", source)
        probe = probe_source(source)
        self.assertEqual((probe["kind"], probe["durationMs"]), ("audio", 2000))
        for operation in (dimensions, source_streams, lambda p: render_frame(p, 1000),
                          lambda p: render_interval_grid(p, [{"atMs": 0}], end_ms=500)):
            with self.subTest(operation=operation), self.assertRaises(ValueError):
                operation(source)

    def test_delay_survives_seek_preview_export_and_explicit_track(self):
        """The default flag on a second track must not silently change the chosen signal."""
        source = self.root / "two.mp4"
        encode("-f", "lavfi", "-i", "testsrc2=s=160x90:r=25:d=2", "-itsoffset", "0.5",
               "-f", "lavfi", "-i", "sine=frequency=880:sample_rate=48000:duration=1.5",
               "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
               "-map", "0:v", "-map", "1:a", "-map", "2:a", "-c:v", "libx264",
               "-c:a", "aac", "-disposition:a:0", "0", "-disposition:a:1", "default", source)
        self.assertLess(tone_start(source, 0, 2)[1], 40)
        proxy = self.root / "preview.webm"
        compatibility_preview(source, proxy)
        output = self.root / "export.mp4"
        export_video(source, {}, output)
        mkv = self.root / "shifted.mkv"
        encode("-i", source, "-map", "0", "-c", "copy", mkv)
        for path in (source, mkv, proxy, output):
            for start in (0, 250, 500):
                with self.subTest(file=path.name, start=start):
                    size, onset = tone_start(path, start)
                    self.assertEqual(size, 16000)
                    self.assertAlmostEqual(onset, 500 - start, delta=40)

    def test_cancelled_decode_releases_renderer(self):
        """Cancellation must not leave the next file waiting for a render slot."""
        source = self.root / "clip.mp4"
        encode("-f", "lavfi", "-i", "testsrc2=s=160x90:r=25:d=1", source)
        stop = Event()
        with analysis_cancellation(stop):
            stop.set()
            for t in (0, 40, 80):
                with self.assertRaises(AnalysisCancelled):
                    render_frame(source, t)
        self.assertEqual(image_dimensions(render_frame(source, 40)), (160, 90))

    def test_abandoned_http_request_stops_before_render(self):
        """A closed editor socket must not start a queued FFmpeg process or send a stale reply."""
        from voice_studio.app.server import Handler

        connection, client = socketpair()
        client.close()
        with connection:
            handler = SimpleNamespace(connection=connection, close_connection=False, file=Mock(),
                                      uploaded_media=lambda **kwargs: nullcontext(self.root / "input"))
            with patch("voice_studio.app.server.compatibility_preview") as encode_preview:
                Handler.render_video_upload(handler, "en", export=False)
            self.assertTrue(handler.close_connection)
            handler.file.assert_not_called()
            encode_preview.assert_not_called()

    def test_rotated_hdr_track_survives_graph_readout(self):
        """Preserve orientation and declared PQ metadata without inferring it from brightness."""
        source = self.root / "hdr.mp4"
        encode("-f", "lavfi", "-i", "testsrc2=s=160x90:r=25:d=1", "-c:v", "libx264",
               "-x264-params", "colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc", source)
        rotated = self.root / "rotated.mov"
        encode("-display_rotation:v:0", "90", "-i", source, "-c", "copy", rotated)
        video = probe_source(source)["streams"][0]
        graph = MediaGraph(1000, "en")
        track = graph.nodes[graph.track("video", video)]
        reported = describe_track({**track, "data": json.dumps(track["data"])})
        self.assertEqual(reported["hdrTransfer"], "PQ")
        self.assertEqual(dimensions(rotated), (90, 160))
        self.assertEqual(image_dimensions(render_frame(rotated, 0)), (90, 160))
