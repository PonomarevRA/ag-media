"""Verify the MCP entry point uses the frame shown at the selected source time."""

import json
from pathlib import Path
from shutil import which
import subprocess
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, skipUnless
from unittest.mock import patch

from mcp.server.fastmcp import FastMCP

from voice_studio.mcp.character_tracking_mcp import register_character_tracking


def _structured(response):
    """Read the tool payload on both structured and text-only SDK versions."""
    return response[1] if isinstance(response, tuple) else json.loads(response[0].text)


class CharacterTrackingMcpTests(IsolatedAsyncioTestCase):
    @skipUnless(which("ffmpeg") and which("ffprobe"), "FFmpeg and ffprobe are unavailable")
    async def test_held_anchor_and_interval_without_following_frames(self):
        """Use native PTS for a held frame and report an anchor-only interval honestly."""
        server = FastMCP("tracking-test")
        self.addCleanup(register_character_tracking(server).close)

        def worker(_, arguments, _imports, *, timeout):
            """Capture the actual decoded times passed to the vision worker."""
            request = json.loads((arguments[0] / "character.json").read_text(encoding="utf-8"))
            samples = [{"timeMs": stamp, "box": request["box"], "basis": "anchor" if i == 0 else "tracked"}
                       for i, (stamp, _) in enumerate(request["frames"])]
            return {"status": "tracked", "stopMs": None, "samples": samples}

        with TemporaryDirectory() as temporary:
            video = Path(temporary) / "animation.mp4"
            subprocess.run(
                ["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=128x96:r=2:d=2",
                 "-c:v", "mpeg4", str(video)],
                check=True, timeout=15,
            )
            args = {"file_path": str(video), "anchor_ms": 850, "box": [.1, .1, .7, .7], "duration_ms": 500}
            with patch("voice_studio.vision.character_track_service.run_worker", side_effect=worker):
                tracked = _structured(await server.call_tool("media_track_character", args))
                anchor_only = _structured(await server.call_tool("media_track_character", {**args, "anchor_ms": 1500}))
            self.assertEqual(tracked["status"], "tracked")
            self.assertEqual(tracked["anchorFrameMs"], 500)
            self.assertEqual([s["timeMs"] for s in tracked["samples"]], [500, 1000])
            self.assertEqual(anchor_only["status"], "no-followup")
            self.assertEqual([s["timeMs"] for s in anchor_only["samples"]], [1500])
