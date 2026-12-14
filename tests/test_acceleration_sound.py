"""Verify bundled sound selection and recovery without loading the system model."""
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import tempfile
import unittest
from unittest.mock import patch

from voice_studio import inference_pilot as policy
from voice_studio.audio import audio_scene


class SoundTests(unittest.TestCase):
    def test_artifacts_match(self):
        """A missing, stale or mismatched helper must yield the original implementation."""
        with tempfile.TemporaryDirectory() as work, patch.object(policy, "ROOT", Path(work)), \
                patch.dict(os.environ, AG_MEDIA_PILOT="1", AG_MEDIA_PILOT_SOUND="auto"):
            target = Path(work) / "bin/audio-scene"
            target.parent.mkdir()
            source = Path(work) / "audio_scene.swift"
            source.write_bytes(b"source")
            target.write_bytes(b"executable")
            target.chmod(0o700)
            self.assertIsNone(policy.sound_helper(source))
            meta = dict(machine=platform.machine(), release=platform.release(),
                        source=sha256(source.read_bytes()).hexdigest(),
                        executable=sha256(target.read_bytes()).hexdigest())
            manifest = target.with_suffix(".json")
            manifest.write_text(json.dumps(meta))
            self.assertEqual(policy.sound_helper(source), target)
            source.write_bytes(b"new")
            self.assertIsNone(policy.sound_helper(source))
            source.write_bytes(b"source")
            manifest.write_text(json.dumps(dict(meta, release="other")))
            self.assertIsNone(policy.sound_helper(source))
            manifest.write_text(json.dumps(meta))
            target.write_bytes(b"changed")
            self.assertIsNone(policy.sound_helper(source))

    def test_failed_bundle(self):
        """A failed bundle must preserve the Studio fallback."""
        with patch.object(policy, "sound_helper", return_value="bundled"), \
                patch.object(audio_scene, "sound_binary", return_value="stock"), \
                patch.object(audio_scene.subprocess, "check_output", side_effect=[b"{}", b"[]"]) as run:
            self.assertEqual(audio_scene.classify(Path("test.wav"), 5000), ([], "done"))
            self.assertEqual([call.args[0][0] for call in run.call_args_list], ["bundled", "stock"])
