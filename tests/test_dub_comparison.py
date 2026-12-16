"""Check model comparisons stay blind until the listener requests the key."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from voice_studio.app.dub_comparison import comparison_audio, comparison_labels, public_comparisons


class VoicePackTests(TestCase):
    def test_require_complete_pack_and_hide_model_labels(self):
        """Show only a complete set of tracks with recognized model labels."""
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        key = "a" * 32
        folder = root / "dub-comparisons" / key
        folder.mkdir(parents=True)
        labels = {"a": "omnivoice16", "b": "qwen17", "c": "omnivoice16-stress"}
        pack = dict(version=1, id=key, title="Test", durationMs=8000, markers=[0, 4000], labels=labels)
        manifest = folder / "manifest.json"
        manifest.write_text(json.dumps(pack))
        for track in ("original", "a", "b"):
            (folder / f"{track}.wav").touch()
        self.assertEqual(public_comparisons(root), [])
        (folder / "c.wav").touch()
        item, = public_comparisons(root)
        self.assertNotIn("labels", item)
        self.assertEqual(comparison_labels(root, key), labels)
        self.assertEqual(comparison_audio(root, key, "c"), folder / "c.wav")
        labels["c"] = "unknown"
        manifest.write_text(json.dumps(pack))
        self.assertEqual(public_comparisons(root), [])
