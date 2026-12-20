"""Verify calibration and worker dispatch with sparse files and no ML dependencies."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from voice_studio.builtin_mods import manager
from voice_studio.core import weight_plan as weights
from voice_studio.core.host_limits import MIB
from voice_studio.synthesis import omni_windows
from voice_studio.workers.model_worker import _f5_engine


class WeightTests(TestCase):
    """Treat weight size, active layers and available physical memory independently."""

    def setUp(self):
        """Use small headers and sparse payloads in an isolated directory."""
        self.path = Path(self.enterContext(TemporaryDirectory())) / "model.safetensors"
        self.enterContext(patch.dict(os.environ, {"VOICE_F5_DEVICE": "cpu", "VOICE_F5_ARCHITECTURE": "F5TTS_Base"}))

    def checkpoint(self, indices=(0, 1, 2)):
        """Generate three distinct eight-MiB blocks with no shared tensors."""
        header = {}
        end = 0
        for i in indices:
            entry = f"ema_model.transformer.transformer_blocks.{i}.weight"
            header[entry] = dict(dtype="F32", data_offsets=[end, end + 8 * MIB], shape=[2 * MIB])
            end += 8 * MIB
        encoded = json.dumps(header).encode()
        with self.path.open("wb") as stream:
            stream.write(len(encoded).to_bytes(8, "little") + encoded)
            stream.truncate(stream.tell() + end)

    def test_phases_and_boundary(self):
        """One large reference phase must not be charged again alongside the decoder."""
        args = dict(shared=2*MIB, blocks=[3*MIB, 5*MIB, 4*MIB], separate=9*MIB, retained_aux=MIB)
        plan = weights.fit(9, **args)
        self.assertEqual((plan.minimum, plan.full, plan.mode, plan.retained), (9, 23, "staged", 0))
        self.assertEqual(weights.fit(11, **args).retained, 1)
        self.assertEqual(weights.fit(23, **args).mode, "full")
        with self.assertRaisesRegex(ValueError, "9 МиБ"):
            weights.fit(8, **args).check()
        self.assertEqual(weights.fit(1, 1, [MIB]).minimum, 2)
        self.assertEqual(weights.fit(8, 0, [7*MIB, MIB, MIB]).retained, 1)

    def test_budget_never_increases_available_memory(self):
        """Reserve runtime headroom and apply both operator ceilings."""
        with patch.object(weights, "host_memory_mib", return_value=4096), \
                patch("voice_studio.model_manager.available_mib", return_value=2000) as available, \
                patch.dict(os.environ, {"AG_MEDIA_WEIGHT_MIB": "3000", "VOICE_MEMORY_MIB": "2200"}):
            self.assertEqual(weights.budget_mib(), 976)
            available.return_value = 8000
            self.assertEqual(weights.budget_mib(), 2048)
            os.environ["AG_MEDIA_WEIGHT_MIB"] = "256"
            self.assertEqual(weights.budget_mib(), 256)
            available.return_value = 1024
            self.assertEqual(weights.budget_mib(), 0)

    def test_layout_and_replacement(self):
        """Check file identity, contiguous ranges, layer indices and bounded headers."""
        self.checkpoint()
        self.assertEqual(weights.calibrate("f5", self.path, 80).retained, 1)
        with self.path.open("r+b") as stream:
            stream.truncate(self.path.stat().st_size - 1)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            weights.calibrate("f5", self.path, 80)
        self.checkpoint((0, 2))
        with self.assertRaisesRegex(ValueError, "Missing"):
            weights.calibrate("f5", self.path, 80)
        self.path.write_bytes((5*MIB).to_bytes(8, "little"))
        self.assertIsNone(weights.catalog_plan("f5", [self.path], 80))
        self.assertIsNone(weights.calibrate("other", self.path, 80))

    def test_catalog_uses_supported_adapter_only(self):
        """
        Show a selected CPU model with a ready runtime when one block fits, hiding its path.
        """
        self.checkpoint()
        provider = dict(id="builtin.f5", origin="builtin", capability="synthesis.tts", enabled=True, selected=True)
        compact = {"providers": [provider], "selections": {"synthesis.tts": provider["id"]}}
        full = {"mods": [dict(id="builtin.f5", manifest={"availability": dict(ready=True, files=[str(self.path)])})]}

        def row(budget):
            """
            Preview the catalog for the supplied weight budget in MiB.
            """
            return manager.enrich_catalog(compact, full, memory_mib=budget)["providers"][0]

        with patch.object(manager, "_local_bytes", return_value=90*MIB), \
                patch.object(manager.engines, "native_tts_readiness", return_value=(True, "Можно запустить")):
            preview = row(80)
            self.assertNotIn(str(self.path), json.dumps(preview))
            self.assertTrue(preview["recommended"])
            self.assertEqual(preview["weightPlan"]["retainedLayers"], 1)
            self.assertFalse(row(71)["recommended"])
            self.assertEqual(row(88)["weightPlan"]["mode"], "full")
            os.environ["VOICE_F5_DEVICE"] = "cuda"
            self.assertNotIn("weightPlan", row(80))
            self.assertFalse(row(80)["recommended"])

    def test_no_eager_retry(self):
        """A low budget stops before an engine import or selects only the streaming engine."""
        self.checkpoint()
        job = dict(device="cpu", architecture="F5TTS_Base", checkpoint=str(self.path))
        adapter = Mock()
        modules = {"voice_studio.synthesis.f5_windows": SimpleNamespace(WindowedF5=adapter)}
        with patch.dict(sys.modules, modules), patch.object(weights, "budget_mib", return_value=71) as budget:
            with self.assertRaisesRegex(ValueError, "72 МиБ"):
                _f5_engine(job)
            adapter.assert_not_called()
            budget.return_value = 72
            self.assertIs(_f5_engine(job), adapter.return_value)
            self.assertEqual(adapter.call_args.args[1].retained, 0)

    def test_omni_multiple_passes(self):
        """The hot layer stays resident and each cold layer gets a fresh lazy binding."""
        mx = Mock()
        mx.load.return_value = {"llm.layers.1.weight": 2, "llm.layers.0.weight": 1}
        hot, cold = Mock(return_value=3), Mock(return_value=4)
        stream = omni_windows.LayerStream([hot, cold], self.path, 1)
        with patch.dict(sys.modules, {"mlx": SimpleNamespace(core=mx), "mlx.core": mx}):
            for _ in range(2):
                self.assertEqual([layer(0) for layer in stream], [3, 4])
        self.assertEqual(mx.eval.call_count, 2)
        self.assertEqual(mx.load.call_count, 2)
        self.assertEqual(cold.load_weights.call_count, 2)
        cold.load_weights.assert_called_with([("weight", 2)])
        hot.load_weights.assert_not_called()
