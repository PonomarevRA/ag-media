"""Verify the distribution's native OCR identity before allowing streamed requests."""
import os
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch

from voice_studio import inference_pilot as pilot


class BundledOCRTests(unittest.TestCase):
    def test_helper_must_match_both_packaged_inputs(self):
        """Any mutation of either the source or signed binary must disable streaming."""
        build = runpy.run_path(str(Path(__file__).resolve().parents[1] / "packaging/build_native.py"))
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, AG_MEDIA_PILOT="1"), \
                patch.object(pilot, "ROOT", Path(tmp)), patch.object(pilot.platform, "system", return_value="Darwin"):
            source = Path(tmp) / "studio/voice_studio/vision/native/scene_ocr.swift"
            binary = Path(tmp) / "bin/scene-ocr"
            for path in (source, binary):
                path.parent.mkdir(parents=True)
                path.write_bytes(b"original")
            binary.chmod(0o700)
            build["record_scene_ocr"](Path(tmp))
            self.assertEqual(pilot.bundled_helper(source, "scene-ocr"), binary)
            for path in (source, binary):
                path.write_bytes(b"changed")
                self.assertIsNone(pilot.bundled_helper(source, "scene-ocr"))
                path.write_bytes(b"original")
