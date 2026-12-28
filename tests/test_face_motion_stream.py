"""Check the physical video clock rather than a nominal frame rate or a minute-long preview."""

import json
from pathlib import Path
from shutil import which
import subprocess
import tempfile
from unittest import TestCase, skipUnless
from importlib.util import find_spec


@skipUnless(which("ffmpeg") and which("ffprobe") and find_spec("numpy"), "Needs FFmpeg and NumPy")
class SourceClockTests(TestCase):
    def test_seek_into_held_slide_and_gap_after_burst(self):
        """Find an image held for seconds, even when the preceding shot fills a probe."""
        from voice_studio.vision.face_motion import read_frames

        for rate, filters, expected in [("1/4", "null", 0), ("25", "select='lt(t,1)+gte(t,4)'", 960)]:
            with self.subTest(rate=rate), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                source = folder / "hold.mp4"
                subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                                f"testsrc2=s=128x96:r={rate}:d=12", "-vf", filters,
                                "-fps_mode", "passthrough", "-c:v", "mpeg4", str(source)], check=True, timeout=15)
                rows, resume = read_frames(source, folder, 0, 3200, 4200, 1)
                self.assertEqual((rows[0]["timeMs"], resume), (expected, 4000))
                self.assertTrue((folder / rows[0]["file"]).is_file())
                rows, resume = read_frames(source, folder, 0, 3200, 3300, 1)
                self.assertEqual((rows[0]["timeMs"], resume), (expected, None))

    def test_fractional_rate_pages_match_stream(self):
        """Use the same PTS across seeks, page boundaries and continuous playback."""
        from voice_studio.vision.face_motion import read_frames
        from voice_studio.workers.face_motion_stream import video_frames

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = folder / "fraction.mp4"
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                            "testsrc2=s=128x96:r=30000/1001:d=2", "-c:v", "mpeg4", str(source)],
                           check=True, timeout=15)
            info = dict(startMs=0, endMs=2000, analysisWidth=128, analysisHeight=96)
            with video_frames(str(source), info) as frames:
                expected = [stamp for stamp, _ in frames]
            rows, resume = read_frames(source, folder, 0, 500, 1500, 1)
            self.assertEqual((rows[0]["timeMs"], resume), (467, 501))
            actual = []
            start = 11
            while start is not None:
                rows, start = read_frames(source, folder, 0, start, 2000, 7)
                actual.extend(row["timeMs"] for row in rows)
                self.assertLessEqual(len(actual), len(expected))
            self.assertEqual(actual, expected)

    def test_variable_rate_long_video(self):
        """Match every native PTS including a long-held image and a frame beyond sixty seconds."""
        from voice_studio.workers.face_motion_stream import video_frames

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "vfr.mp4"
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                            "testsrc2=s=160x96:r=5:d=64", "-vf",
                            r"select='not(mod(n\,17))+eq(n\,301)+eq(n\,302)+eq(n\,304)'",
                            "-fps_mode", "vfr", "-c:v", "mpeg4", str(source)], check=True, timeout=20)
            data = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                            "-show_entries", "frame=pts_time", "-of", "json", str(source)],
                                           timeout=20)
            expected = [round(float(row["pts_time"]) * 1000) for row in json.loads(data)["frames"]]
            info = dict(startMs=0, endMs=64000, analysisWidth=120, analysisHeight=72)
            with video_frames(str(source), info) as frames:
                samples = []
                for stamp, image in frames:
                    self.assertEqual(image.shape, (72, 120, 3))
                    samples.append(stamp)
            self.assertEqual(samples, expected)
            self.assertIn(60400, samples)
            with video_frames(str(source), info) as frames:
                self.assertEqual(next(frames)[0], 0)
