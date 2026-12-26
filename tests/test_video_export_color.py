"""Exercise real export and proxy color paths with short, generated ramps."""

from pathlib import Path
from shutil import which
import subprocess
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from voice_studio.speech.media_transcript import FORMATS, audio_offset, compatibility_preview
from voice_studio.vision.video_color import SDR, color_notice, probe_color, render_color, tone_map_available
from voice_studio.vision.video_export import export_video


def ramp(path, transfer="bt709", full=False):
    """Generate four neutral patches in a tagged 10-bit stream."""
    hdr = transfer != "bt709"
    values = "80+260*floor(X/40)" if not full else "48+306*floor(X/40)"
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
        f"nullsrc=s=160x90:r=5:d=0.4,format=yuv420p10le,geq=lum='{values}':cb=512:cr=512",
        "-vf", f"setparams=color_primaries={'bt2020' if hdr else 'bt709'}:color_trc={transfer}",
        "-c:v", "libx264", "-threads", "1", "-color_trc", transfer,
        "-color_primaries", "bt2020" if hdr else "bt709", "-colorspace", "bt2020nc" if hdr else "bt709",
        "-color_range", "pc" if full else "tv", str(path),
    ], check=True, timeout=10)


def levels(path):
    """Decode each patch center to compare actual brightness independently of metadata."""
    pixels = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(path), "-vf", "scale=160:90", "-frames:v", "1",
        "-pix_fmt", "gray", "-f", "rawvideo", "-",
    ], timeout=10)
    return [pixels[160 * 45 + x] for x in (20, 60, 100, 140)]


class VideoColorTests(TestCase):
    def test_ambiguous_or_unavailable_conversion_is_blocked(self):
        with patch("voice_studio.vision.video_color.tone_map_available", return_value=False):
            for stream in ({"color_transfer": "arib-std-b67"}, {"color_primaries": "bt2020"},
                           dict(color_transfer="smpte2084", color_primaries="bt2020", color_space="bt2020nc")):
                self.assertFalse(color_notice(stream)["canToneMap"])
                with self.assertRaisesRegex(ValueError, "zscale"):
                    render_color(stream, tone_map=True)


@skipUnless(which("ffmpeg") and which("ffprobe"), "FFmpeg and ffprobe required")
class VideoColorRenderingTests(TestCase):
    def test_sdr_keeps_range_tags_and_patch_levels(self):
        for full in (False, True):
            with self.subTest(full=full), TemporaryDirectory() as folder:
                source, output = Path(folder) / "input.mp4", Path(folder) / "export.mp4"
                ramp(source, full=full)
                export_video(source, {}, output)
                proxy = Path(folder) / "preview.webm"
                compatibility_preview(source, proxy)
                expected = levels(source)
                for target in (output, proxy):
                    expected_range = "pc" if full and target == output else "tv"
                    self.assertEqual(probe_color(target, FORMATS), dict(SDR, color_range=expected_range))
                    for before, after in zip(expected, levels(target)):
                        self.assertLessEqual(abs(before - after), 4)

    def test_hdr_requires_consent_and_maps_both_outputs(self):
        if not tone_map_available():
            self.skipTest("FFmpeg build lacks HDR conversion")
        for transfer, label in (("smpte2084", "PQ"), ("arib-std-b67", "HLG")):
            with self.subTest(transfer=transfer), TemporaryDirectory() as folder:
                source, output, proxy = [Path(folder) / name for name in ("input.mp4", "export.mp4", "preview.webm")]
                ramp(source, transfer)
                self.assertEqual(color_notice(probe_color(source, FORMATS)), {"hdrTransfer": label, "canToneMap": True})
                notice = {}
                self.assertEqual(audio_offset(source, video_color=notice), 0)
                self.assertEqual(notice, {"hdrTransfer": label, "canToneMap": True})
                plan = {"format": "preview-v1", "width": 160, "height": 90, "samples": []}
                with self.assertRaisesRegex(ValueError, "Подтверди"):
                    export_video(source, plan, output)
                self.assertFalse(output.exists())
                self.assertFalse((Path(folder) / "technical.ass").exists())
                export_video(source, dict(plan, toneMap=True), output)
                compatibility_preview(source, proxy)
                self.assertEqual(probe_color(output, FORMATS), SDR)
                self.assertEqual(probe_color(proxy, FORMATS), SDR)
                mapped = levels(output)
                self.assertTrue(all(a < b for a, b in zip(mapped, mapped[1:])), mapped)
                self.assertGreater(max(abs(a - b) for a, b in zip(mapped, levels(source))), 10)
                self.assertLessEqual(max(abs(a - b) for a, b in zip(mapped, levels(proxy))), 5)
