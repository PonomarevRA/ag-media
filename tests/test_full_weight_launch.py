"""Guard native synthesis routes which cannot unload layers."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from voice_studio.core import full_weight_launch as launch, synthesis_launch, synthesis_memory, weight_plan
from voice_studio.core.host_limits import MIB
from voice_studio.synthesis import commercial_voice as voice

try:
    from ag_container import launch as sdk
except ImportError:
    sdk = None


def checkpoint(path, tensor, size):
    """Write a sparse safetensors fixture with a single, fully accounted payload."""
    header = json.dumps({tensor: dict(dtype="F32", shape=[size // 4], data_offsets=[0, size])}).encode()
    with path.open("wb") as stream:
        stream.write(len(header).to_bytes(8, "little") + header)
        stream.truncate(stream.tell() + size)


class FullWeightTests(unittest.TestCase):
    """Model and codec must fit together before starting the worker."""

    def setUp(self):
        """Make two shards and a speech codec whose headers push the sum above one MiB."""
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {"VOICE_MODELS_DIR": str(root),
                                                 "AG_MEMORY_BUDGET_DIR": str(root)}, clear=True))
        self.enterContext(patch("voice_paths.MODELS_DIR", root))
        self.planner = self.enterContext(patch.object(synthesis_launch, "planner", return_value=sdk or True))
        self.pool = synthesis_memory._WorkerPool()
        self.enterContext(patch.object(synthesis_memory, "_POOL", self.pool))
        self.enterContext(patch.object(weight_plan, "memory_sample", return_value=(4096, 4096)))
        self.folder = root / "commercial/qwen"
        (self.folder / "speech_tokenizer").mkdir(parents=True)
        for name in ("config.json", "merges.txt", "vocab.json", "tokenizer_config.json", "speech_tokenizer/config.json"):
            (self.folder / name).write_text('{"fixture":true}')
        index = {"weight_map": {"a": "a.safetensors", "b": "b.safetensors"}}
        (self.folder / "model.safetensors.index.json").write_text(json.dumps(index))
        for key in ("a", "b"):
            checkpoint(self.folder / index["weight_map"][key], key, MIB // 4)
        self.codec = self.folder / "speech_tokenizer/model.safetensors"
        checkpoint(self.codec, "codec", MIB // 2)

    def test_shards_and_codec_are_one_group(self):
        """Round once across all files. No partial route is advertised below the total."""
        primary, layout = launch.prepare("qwen")
        self.assertEqual(primary.name, "a.safetensors")
        self.assertEqual((layout.minimum, layout.full, layout.layers), (2, 2, 1))
        self.assertEqual(launch.catalog_plan("qwen", 1)["mode"], "blocked")
        self.assertEqual(launch.catalog_plan("qwen", 2)["mode"], "full")

    def test_full_group_without_sdk_still_obeys_live_headroom(self):
        """
        Keep the tokenizer in the charge even if only the local planner is installed.
        """
        self.planner.return_value = None
        with patch.dict(os.environ, AG_MEMORY_BUDGET_MIB="1025"):
            estimate = launch.catalog_plan("qwen")
            self.assertEqual((estimate["mode"], estimate["requiredMiB"]), ("blocked", 1026))
            manual = launch.catalog_plan("qwen", 2)
            self.assertEqual((manual["mode"], manual["budgetSource"]), ("full", "simulation"))

    def test_pinned_tokenizer(self):
        """A broken or replaced S3 snapshot must invalidate its cost immediately."""
        directory = self.folder.parent / "chatterbox"
        directory.mkdir()
        for name in ("config.json", "tokenizer.json"):
            (directory / name).write_text('{"fixture":true}')
        checkpoint(directory / "model.safetensors", "main", MIB)
        repo, revision = voice.REVISIONS["s3tokenizer"]
        cache = directory.parent / "hub" / ("models--" + repo.replace("/", "--"))
        snapshot = cache / "snapshots" / revision
        snapshot.mkdir(parents=True)
        (cache / "refs").mkdir()
        pointer = cache / "refs/main"
        pointer.write_text(revision)
        (snapshot / "config.json").write_text('{"fixture":true}')
        checkpoint(snapshot / "model.safetensors", "codec", MIB)
        self.assertEqual(launch.prepare("chatterbox")[1].minimum, 3)
        pointer.write_text("../invalid")
        self.assertIsNone(launch.catalog_plan("chatterbox", 10))
        with self.assertRaisesRegex(ValueError, "токенизатора"):
            launch.prepare("chatterbox")

    def test_missing_codec_and_legacy_bundle(self):
        """A broken MLX installation is hidden. An older SDK keeps its previous behavior."""
        self.codec.unlink()
        self.assertIsNone(launch.catalog_plan("qwen", 2))
        with self.assertRaisesRegex(ValueError, "токенизатора"):
            launch.prepare("qwen")
        self.planner.return_value = None
        self.assertEqual(launch.prepare("qwen"), (None, None))
        self.assertIsNone(launch.catalog_plan("qwen", 2))

    @unittest.skipUnless(sdk, "Requires the private launch SDK")
    def test_worker_budget_and_failure(self):
        """An admitted worker gets the declared amount. Errors release its reservation once."""
        os.environ["AG_MEDIA_WEIGHT_MIB"] = "1"
        self.enterContext(patch.object(voice.resident, "try_generate", return_value=False))
        self.enterContext(patch.object(voice, "runtime_environment", side_effect=lambda _, env: env))
        worker = self.enterContext(patch.object(voice, "run_worker", side_effect=TimeoutError))
        self.assertEqual(launch.catalog_plan("qwen")["reason"], "weight_limit")
        with self.assertRaisesRegex(ValueError, "2 МиБ"):
            voice.generate("qwen", "{}", 5)
        worker.assert_not_called()
        os.environ["AG_MEDIA_WEIGHT_MIB"] = "2"
        self.assertEqual(launch.catalog_plan("qwen")["requiredMiB"], 1026)
        with self.assertRaises(TimeoutError):
            voice.generate("qwen", "{}", 5)
        worker.assert_called_once()
        self.assertEqual(worker.call_args.kwargs["env"]["AG_MEDIA_WEIGHT_MIB"], "2")
        self.assertEqual(worker.call_args.kwargs["input"], "{}")
        self.assertEqual(worker.call_args.args[0][-1], "qwen")
        self.assertFalse(self.pool.active)
