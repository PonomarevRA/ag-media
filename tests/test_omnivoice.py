"""Exercise OmniVoice routing and input safety without importing Metal."""

import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from voice_studio.mod_runtime import execution_scope, registry
from voice_studio.synthesis import omnivoice
from voice_studio.synthesis.engines import generate
from voice_studio.synthesis.video_dub import dub_provider


class OmniVoiceTests(TestCase):
    def test_installer_verifies_before_publishing(self):
        """A failed download must leave a previously installed model untouched."""
        folder = Path(self.enterContext(TemporaryDirectory())) / "omnivoice"
        folder.mkdir()
        entry = folder / "config.json"
        entry.write_bytes(b"old")
        assets = {"config.json": (3, hashlib.sha256(b"new").hexdigest())}

        def download(*, repo_id, revision, local_dir, allow_patterns):
            """Provide the pinned files without the optional Hugging Face runtime."""
            self.assertEqual((repo_id, revision), ("repo", "rev"))
            for name in allow_patterns:
                target = local_dir / name
                target.parent.mkdir(exist_ok=True, parents=True)
                target.write_bytes(data)

        with patch.dict(sys.modules, {"huggingface_hub": SimpleNamespace(snapshot_download=download)}), \
                patch.object(omnivoice, "ARTIFACTS", assets):
            from voice_studio.synthesis.setup_commercial_voices import install_omnivoice
            data = b"bad"
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                install_omnivoice("repo", "rev", folder)
            self.assertEqual(entry.read_bytes(), b"old")
            data = b"new"
            install_omnivoice("repo", "rev", folder)
            self.assertEqual(entry.read_bytes(), b"new")

    def test_pinned_inputs(self):
        """A missing codec or a corrupted checkpoint cannot pass verification."""
        folder = Path(self.enterContext(TemporaryDirectory()))
        digest = hashlib.sha256(b"AB").hexdigest()
        assets = {"config.json": (2, digest), "audio_tokenizer/model.safetensors": (2, digest)}
        with patch.object(omnivoice, "ARTIFACTS", assets):
            (folder / "config.json").write_bytes(b"AB")
            self.assertFalse(omnivoice.weights_ready(folder))
            codec = folder / "audio_tokenizer/model.safetensors"
            codec.parent.mkdir()
            codec.write_bytes(b"A")
            self.assertFalse(omnivoice.weights_ready(folder))
            codec.write_bytes(b"AC")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                omnivoice.verify_weights(folder)
            codec.write_bytes(b"AB")
            self.assertTrue(omnivoice.weights_ready(folder))
            omnivoice.verify_weights(folder)

    def test_require_recording_and_transcript(self):
        """Do not silently invent a speaker when a prompt is incomplete."""
        for refs in ([], [{"path": __file__, "text": " "}], [{"path": "", "text": "Текст"}]):
            with self.subTest(refs=refs), self.assertRaises(ValueError):
                omnivoice.render({"references": refs})

    def test_clone_settings_frozen_for_dub_and_take(self):
        """Use the same reference, transcript and seed with both quality settings."""
        current = registry().snapshot()
        job = {"references": [{"path": "/test/example.wav", "text": "Неужели?"}],
               "seed": 7, "language": "ru", "text": "Уже утро?", "output": "/test/out.wav"}
        for mode in ("quality", "preview"):
            trial = current.for_candidate("synthesis.tts", "builtin.omnivoice", mode)
            with execution_scope(trial), patch("voice_studio.synthesis.commercial_voice.generate") as local:
                self.assertEqual(dub_provider(), "omnivoice")
                generate("qwen", job, False)
            name, payload, _ = local.call_args.args
            self.assertEqual(name, "omnivoice")
            self.assertEqual(json.loads(payload), {**job, "omniQuality": mode})
            self.assertNotIn("omniQuality", job)

    def test_phrase_boundaries(self):
        """Only split long takes at whitespace, preferring ends of sentences."""
        text = "Первое слово. Ещё пара слов, а потом следующее."
        parts = list(omnivoice.phrases(text, 21))
        self.assertEqual(parts[0], "Первое слово.")
        self.assertEqual(" ".join(parts), text)
        self.assertTrue(all(0 < len(part) <= 21 for part in parts))
        with self.assertRaises(ValueError):
            list(omnivoice.phrases("а" * 170))

    def test_reference_timing(self):
        """Apply normal speaking pace while bounding atypically slow prompts."""
        estimator = Mock()
        estimator.estimate_duration.side_effect = [50, 45, 600, 45]
        self.assertEqual(omnivoice.duration_seconds(estimator, "Привет", "Образец", 45), 2)
        self.assertLess(omnivoice.duration_seconds(estimator, "Привет", "Образец", 450), 3)
