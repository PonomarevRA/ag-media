"""Opt-in isolated browser round trip through the Studio preview and export routes."""

from array import array
from base64 import b64decode
from json import dumps
import os
from pathlib import Path
from shutil import which
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
from unittest import TestCase, skipUnless

from voice_studio.app.server import Handler, StudioServer
from voice_studio.audio.timeline_spectrogram import measure_spectrogram


def tone_columns(folder):
    """Return measured bands for a 440 → 880 Hz transition at exactly one second."""
    wav = folder / "tones.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=440:r=16000:d=1",
                    "-f", "lavfi", "-i", "sine=880:r=16000:d=1", "-filter_complex",
                    "[0:a][1:a]concat=n=2:v=0:a=1", wav], check=True, timeout=10)
    return measure_spectrogram(wav, 0, 2000, 16_000)


class BrowserPlaybackTests(TestCase):
    @skipUnless(which("ffmpeg"), "Requires FFmpeg")
    def test_tone_transition(self):
        """Verify the raster boundary within one column, independent of display zoom."""
        with TemporaryDirectory() as raw:
            report = tone_columns(Path(raw))
        width = report["columns"]
        data = b64decode(report["pixels"])
        peaks = []
        for i in range(width):
            column = data[i::width]
            peaks.append(column.index(max(column)))
        self.assertLess(peaks[-3], peaks[2])
        transition = (peaks[-3] + peaks[2]) / 2
        self.assertTrue(all(p > transition for p in peaks[2:width // 2 - 1]))
        self.assertTrue(all(p < transition for p in peaks[width // 2 + 1:-2]))

    @skipUnless(os.getenv("VOICE_PLAYWRIGHT_MODULE") and which("ffmpeg"), "Requires Playwright and FFmpeg")
    def test_proxy_switch_and_spectrogram(self):
        """Inspect real browser pixels and independently decode the downloaded technical MP4."""
        with TemporaryDirectory() as raw, StudioServer(("127.0.0.1", 0), Handler) as server:
            folder = Path(raw)
            server.studio = SimpleNamespace(root=folder)
            for color, hz in (("red", 440), ("blue", 880)):
                # FFV1 forces a compatible WebM even on machines with native AVC support.
                subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                                f"color={color}:s=320x180:r=25:d=2", "-f", "lavfi", "-i",
                                f"sine=frequency={hz}:d=2", "-c:a", "pcm_s16le", "-c:v", "ffv1",
                                folder / f"{color}.mkv"], check=True, timeout=10)
            (folder / "spectrum.json").write_text(dumps(tone_columns(folder)))
            worker = Thread(target=server.serve_forever, kwargs={"poll_interval": .05}, daemon=True)
            worker.start()
            try:
                script = Path(__file__).with_name("media_browser_roundtrip.mjs")
                subprocess.run(["node", script, f"http://127.0.0.1:{server.server_port}", folder],
                               check=True, timeout=45)
            finally:
                server.shutdown()
                worker.join(timeout=3)
            pixel = subprocess.check_output(["ffmpeg", "-v", "error", "-i", folder / "out.mp4",
                                             "-vf", "crop=32:32:144:74,scale=1:1", "-frames:v", "1",
                                             "-pix_fmt", "rgb24", "-f", "rawvideo", "-"], timeout=10)
            self.assertGreater(pixel[0], 180)
            self.assertLess(pixel[2], 50)
            pcm = subprocess.check_output(["ffmpeg", "-v", "error", "-i", folder / "out.mp4",
                                           "-ss", "0.5", "-t", "1", "-ac", "1", "-ar", "16000",
                                           "-f", "s16le", "-"], timeout=10)
            samples = array("h", pcm)
            crossings = sum(a <= 0 < b for a, b in zip(samples, samples[1:]))
            self.assertAlmostEqual(crossings, 440, delta=3)
