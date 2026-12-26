"""Offline checks of native frames, off-keyframe edits and delivered track identity."""

from array import array
from bisect import bisect_right
from io import BytesIO
import json
from pathlib import Path
from shutil import which
import subprocess
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch
import wave

from test_media_container_clocks import encode, sequential_frames, tone_start
from voice_studio.graph.media_graph_frame import image_dimensions, render_audio, render_frame
from voice_studio.graph.media_graph_ingest import extract_speech, probe_source
from voice_studio.graph.media_graph_interval_frames import decode_frames
from voice_studio.synthesis.video_dub import DUB_FILES, mux_tracks, source_streams
from voice_studio.vision.video_export import dimensions, export_video


def streams(path):
    """Read output metadata independently of the Studio importer."""
    data = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries",
        "stream=index,codec_type:stream_disposition=attached_pic,default:stream_tags=handler_name,language",
        "-of", "json", path], timeout=10)
    return json.loads(data)["streams"]


def pixels(png):
    """Convert a screenshot to RGB without a runtime image-library dependency."""
    return subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
        input=png, timeout=10)


def frequency(path, index):
    """Count positive crossings during a steady half second of the chosen track."""
    with wave.open(BytesIO(render_audio(path, 900, 500, index))) as wav:
        samples = array("h", wav.readframes(wav.getnframes()))
    return 2 * sum(left <= 0 < right for left, right in zip(samples, samples[1:]))


def edited_pulses(root):
    """Cut eight 16 s sections from a long GOP source, dropping two seconds at each join."""
    original = root / "source.mp4"
    # Every source cut is at an odd second while keyframes occur only on even seconds.
    encode("-f", "lavfi", "-i", "color=black:s=96x64:r=25:d=144",
           "-f", "lavfi", "-i", "aevalsrc='0.3*sin(2*PI*800*t)*between(mod(t,1),0.48,0.64)':s=16000:d=144",
           "-vf", "drawbox=color=white:t=fill:enable='between(mod(n,25),12,15)'",
           "-c:v", "libx264", "-g", "50", "-sc_threshold", "0", "-c:a", "aac", original)
    filters = []
    inputs = []
    for index in range(8):
        start = 1 + index * 18
        filters.append(f"[0:v]trim=start={start}:duration=16,setpts=PTS-STARTPTS[v{index}]")
        filters.append(f"[0:a]atrim=start={start}:duration=16,asetpts=PTS-STARTPTS[a{index}]")
        inputs.append(f"[v{index}][a{index}]")
    filters.append("".join(inputs) + "concat=n=8:v=1:a=1[v][a]")
    output = root / "edits.mp4"
    encode("-i", original, "-filter_complex", ";".join(filters), "-map", "[v]", "-map", "[a]",
           "-c:v", "libx264", "-g", "50", "-c:a", "aac", output)
    return output


class StreamOrderTests(TestCase):
    def test_artwork_before_rotated_movie(self):
        """Exercise the order that MP4 muxers normally rearrange when writing fixtures."""
        info = {"format": {"duration": "1"}, "streams": [
            {"index": 0, "codec_type": "video", "codec_name": "mjpeg", "disposition": {"attached_pic": 1}},
            {"index": 1, "codec_type": "video", "codec_name": "png", "disposition": {"timed_thumbnails": 1}},
            {"index": 2, "codec_type": "video", "codec_name": "h264", "width": 160, "height": 96,
             "side_data_list": [{}, {"rotation": 90}]},
            {"index": 3, "codec_type": "audio", "codec_name": "aac"},
        ]}
        with patch("subprocess.check_output", return_value=json.dumps(info)):
            source = Path(__file__).resolve()
            video, audio = probe_source(source)["streams"]
            self.assertEqual((video["index"], video["width"], video["height"], audio["index"]), (2, 96, 160, 3))
            self.assertEqual(source_streams(source), (1000, "h264", "aac"))


@skipUnless(which("ffmpeg") and which("ffprobe"), "FFmpeg and ffprobe required")
class MediaTimelineIntegrityTests(TestCase):
    def setUp(self):
        """Isolate source, cache identity and output paths for each case."""
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def test_seven_joins_on_two_container_clocks(self):
        """Seek out of order around all seven joins, at 120 s and near EOF."""
        edited = edited_pulses(self.root)
        matroska = self.root / "edits.mkv"
        encode("-i", edited, "-c", "copy", matroska)
        seconds = [0, 127, 120]
        for boundary in range(16, 128, 16):
            seconds.extend([boundary, boundary - 1])
        for path in (edited, matroska):
            offsets = []
            # AAC priming shifts the entire MKV clock, including the first flash.
            origin = probe_source(path)["streams"][0]["startMs"]
            for second in seconds:
                with self.subTest(path=path.name, second=second):
                    start = origin + second * 1000
                    size, offset = tone_start(path, start)
                    self.assertEqual(size, 16000)
                    self.assertAlmostEqual(offset, 480, delta=40)
                    offsets.append(offset)
                    self.assertGreater(pixels(render_frame(path, start + 550))[0], 210)
            self.assertEqual(len(offsets), len(seconds))
            self.assertLessEqual(max(offsets) - min(offsets), 40)

    def test_native_clock_after_webm_seeks_and_mkv_remux(self):
        """Repeated and reversed seeks must agree with full linear decoding."""
        mp4 = self.root / "first.mp4"
        mkv = self.root / "rewrapped.mkv"
        final = self.root / "final.mp4"
        webm = self.root / "sample.webm"
        encode("-f", "lavfi", "-i", "testsrc2=s=160x90:r=25:d=2", "-c:v", "libx264", mp4)
        encode("-i", mp4, "-c", "copy", mkv)
        encode("-i", mkv, "-c", "copy", final)
        encode("-i", mp4, "-c:v", "libvpx-vp9", "-deadline", "realtime", webm)
        self.assertIsNone(probe_source(webm)["streams"][0]["durationMs"])
        for path in (mkv, final, webm):
            folder = self.root / (path.name + "-ref")
            folder.mkdir()
            times, frames = sequential_frames(path, folder)
            self.assertEqual((len(times), len(frames)), (50, 50))
            for time in [1960, 0, 799, 800, 801, 1920, 0, 1960]:
                with self.subTest(file=path.name, time=time):
                    self.assertTrue(render_frame(path, time) == frames[bisect_right(times, time) - 1])
            rows = decode_frames(path, folder, [0, 800, 1960], 2000, 320, 10)
            self.assertEqual([r["time"] for r in rows], [0, 800, 1960])

    def test_movie_and_cover_either_mapping_order(self):
        """MP4 normalizes the poster to the last stream even when mapped first."""
        for first in (True, False):
            source = self.root / f"poster-{first}.mp4"
            mapping = ("2:v", "0:v") if first else ("0:v", "2:v")
            encode("-f", "lavfi", "-i", "testsrc2=s=160x96:r=25:d=1",
                   "-f", "lavfi", "-i", "sine=frequency=680:d=1",
                   "-f", "lavfi", "-i", "color=blue:s=100x100:d=0.04",
                   "-map", mapping[0], "-map", "1:a", "-map", mapping[1],
                   f"-c:v:{int(first)}", "libx264", f"-c:v:{int(not first)}", "mjpeg",
                   f"-disposition:v:{int(not first)}", "attached_pic", source)
            self.assertEqual(sum(s["disposition"]["attached_pic"] for s in streams(source)), 1)
            self.assertEqual(source_streams(source), (1000, "h264", "aac"))
            self.assertEqual(dimensions(source), (160, 96))
            self.assertEqual(len(probe_source(source)["streams"]), 2)
            self.assertFalse(render_frame(source, 0) == render_frame(source, 800))

    def test_audio_before_first_video_packet(self):
        """A late first video packet must not silence the microphone before the screen opens."""
        source = self.root / "screen.mp4"
        encode("-itsoffset", "4", "-f", "lavfi", "-i", "testsrc2=s=160x90:r=30:d=2",
               "-f", "lavfi", "-i", "sine=frequency=300:d=6", "-fps_mode", "passthrough",
               "-c:v", "libx264", "-c:a", "aac", source)
        audio = probe_source(source)["streams"][1]
        for start in (0, 2500, 3200, 4000):
            with self.subTest(start=start):
                size, onset = tone_start(source, start)
                self.assertEqual(size, 16000)
                self.assertLess(onset, 1)
                path, offset, duration = extract_speech(source, self.root, start, start + 1000, audio)
                self.assertTrue(path.is_file())
                self.assertEqual((offset, duration), (0, 1000))

    def test_original_and_dub_track_identity(self):
        """Preserve a half-second lead or delay and explicitly tag every mixed track."""
        mixed, _, output, _ = DUB_FILES["ru"]
        clean = self.root / "clean.wav"
        for path, hz in [(self.root / mixed, 600), (clean, 900)]:
            encode("-f", "lavfi", "-i", f"sine=frequency={hz}:sample_rate=24000:d=2", path)
        for lead in (False, True):
            source = self.root / f"lead-{lead}.mp4"
            encode("-itsoffset", "0.5" if lead else "0", "-f", "lavfi", "-i", "testsrc2=s=160x90:r=30:d=2",
                   "-itsoffset", "0" if lead else "0.5", "-f", "lavfi", "-i", "sine=frequency=300:d=2",
                   "-f", "lavfi", "-i", "sine=frequency=1200:d=2", "-map", "0:v", "-map", "1:a", "-map", "2:a",
                   "-fps_mode", "passthrough", "-c:v", "libx264", "-c:a", "aac",
                   "-disposition:a:0", "0", "-disposition:a:1", "default", source)
            _, video, audio = source_streams(source)
            mux_tracks(source, self.root, "en", "ru", video, audio, clean if lead else None)
            target = self.root / output
            tracks = [row for row in streams(target) if row["codec_type"] == "audio"]
            names = ["Original", "Russian dub", "Russian dub (clean)"] if lead else ["Original", "Russian dub"]
            self.assertEqual([row["tags"]["handler_name"] for row in tracks], names)
            video_start = probe_source(target)["streams"][0]["startMs"]
            self.assertAlmostEqual(video_start, 500 if lead else 0, delta=40)
            self.assertAlmostEqual(tone_start(target, 0)[1], 0 if lead else 500, delta=40)
            self.assertAlmostEqual(tone_start(target, 250)[1], 0 if lead else 250, delta=40)
            for index, row in enumerate(tracks):
                self.assertEqual(row["tags"]["language"], "eng" if index == 0 else "rus")
                self.assertEqual(row["disposition"]["default"], int(index == 0))
                self.assertAlmostEqual(frequency(target, row["index"]), (index + 1) * 300, delta=4)

    def test_rotated_corner_crops_and_exported_frame(self):
        """An OCR-region crop and a browser stroke must both use display coordinates."""
        base = self.root / "corners.mp4"
        colors = ["red", "lime", "blue", "white"]
        corners = [(0, 0), (1, 0), (1, 1), (0, 1)]
        boxes = [f"drawbox=x={x * 128}:y={y * 64}:w=32:h=32:color={color}:t=fill"
                 for (x, y), color in zip(corners, colors)]
        encode("-f", "lavfi", "-i", "color=black:s=160x96:r=25:d=1",
               "-vf", ",".join(boxes), "-c:v", "libx264", base)
        for turns in range(4):
            source = self.root / f"turned-{turns}.mov"
            encode("-display_rotation:v:0", str(turns * 90), "-i", base, "-c", "copy", source)
            width, height = (96, 160) if turns % 2 else (160, 96)
            self.assertEqual(dimensions(source), (width, height))
            x, y = corners[-turns]
            left, top = x * (width - 32), y * (height - 32)
            crop = (left / width, top / height, 32 / width, 32 / height)
            png = render_frame(source, 400, region=crop)
            self.assertEqual(image_dimensions(png), (32, 32))
            red, green, blue = pixels(png)[(16 * 32 + 16) * 3:][:3]
            self.assertGreater(red - max(green, blue), 180)
            output = self.root / f"overlay-{turns}.mp4"
            stroke = ["stroke", "#ffffff", left + 4, top + 4, 24, 24, 4, []]
            export_video(source, dict(format="preview-v1", width=width, height=height,
                                      samples=[[0, 1000, [stroke]]]), output)
            self.assertEqual(dimensions(output), (width, height))
            image = pixels(render_frame(output, 400))
            center = ((top + 16) * width + left + 16) * 3
            self.assertGreater(image[center] - image[center + 1], 160)
            white = [i for i in range(32) if image[center + (i - 16) * 3 + 1] > 160]
            self.assertAlmostEqual(min(white), 2, delta=2)
            self.assertAlmostEqual(max(white), 29, delta=2)
