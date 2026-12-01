"""Verify that a background is served only for its exact source and time window."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from voice_studio.app.shot_backgrounds import background_path, shot_background


class ShotBackgroundTests(TestCase):
    def test_source_interval_and_fixed_image_route(self):
        """Adjacent plans use half-open windows and assets are scoped to the source digest."""
        with TemporaryDirectory() as folder:
            workspace = Path(folder)
            source = "1" * 64
            index = workspace / "shot-backgrounds" / source
            index.mkdir(parents=True)
            (index / "manifest.json").write_text(json.dumps({"sourceDigest": source, "shots": [
                {"number": 1, "startMs": 0, "endMs": 200, "kind": "approximate"},
                {"number": 2, "startMs": 200, "endMs": 400, "kind": "source-frame"},
            ]}))
            (index / "1.png").write_bytes(b"test fixture")
            (index / "2.png").write_bytes(b"test fixture")
            self.assertEqual(shot_background(workspace, source, 199)["kind"], "approximate")
            self.assertEqual(shot_background(workspace, source, 200)["imageUrl"],
                             f"/api/shot-background-image/{source}/2.png")
            self.assertIsNone(shot_background(workspace, source, 400))
            self.assertIsNone(shot_background(workspace, "2" * 64, 250))
            self.assertIsNone(background_path(workspace, "..", "1.png"))
            (index / "2.png").unlink()
            (index / "2.png").symlink_to(index / "1.png")
            self.assertIsNone(shot_background(workspace, source, 200))
