"""Verify calibration and worker dispatch with sparse files and no ML dependencies."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from voice_studio.builtin_mods import manager
from voice_studio.core import weight_plan as weights
from voice_studio.core.host_limits import MIB
from voice_studio.core import synthesis_memory
from voice_studio.core.synthesis_memory import worker_slot
from voice_studio.synthesis import commercial_voice, engines, omni_windows
from voice_studio.workers.model_worker import _f5_engine


class WeightTests(TestCase):
    """Treat weight size, active layers and available physical memory independently."""

    def setUp(self):
        """Use small headers and sparse payloads in an isolated directory."""
        self.path = Path(self.enterContext(TemporaryDirectory())) / "model.safetensors"
        self.enterContext(patch.dict(os.environ, {
            "VOICE_F5_DEVICE": "cpu", "VOICE_F5_ARCHITECTURE": "F5TTS_Base",
            "AG_MEDIA_WEIGHT_MIB": "", "VOICE_MEMORY_MIB": "", "AG_MEDIA_RUNTIME_RESERVE_MIB": "",
        }))

    def checkpoint(self, indices=(0, 1, 2), *, omni=False):
        """Generate three distinct eight-MiB blocks with no shared tensors."""
        header = {}
        end = 0
        prefix = "llm.layers" if omni else "ema_model.transformer.transformer_blocks"
        for i in indices:
            entry = f"{prefix}.{i}.weight"
            header[entry] = dict(dtype="BF16" if omni else "F32", data_offsets=[end, end + 8 * MIB],
                                 shape=[4 * MIB if omni else 2 * MIB])
            end += 8 * MIB
        encoded = json.dumps(header).encode()
        target = self.path.with_name("omni.safetensors") if omni else self.path
        with target.open("wb") as stream:
            stream.write(len(encoded).to_bytes(8, "little") + encoded)
            stream.truncate(stream.tell() + end)
        return target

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

    def test_runtime_floor_and_operator_headroom(self):
        """Allow extra runtime space but never silently reduce the default reserve."""
        with patch.object(weights, "memory_sample", return_value=(8192, 2400)):
            for value in ("", "0", "512", "-1", "bad", "987654321"):
                os.environ["AG_MEDIA_RUNTIME_RESERVE_MIB"] = value
                self.assertEqual(weights.budget_mib(), 1376)
            os.environ["AG_MEDIA_RUNTIME_RESERVE_MIB"] = "2048"
            self.assertEqual(weights.budget_mib(), 352)

    def test_concurrent_ceilings_and_recovery(self):
        """Reserve one full prefix and a smaller sibling without mutating shared env."""
        self.checkpoint()
        env = {"AG_MEDIA_WEIGHT_MIB": "168"}
        with patch.dict(os.environ, env), patch.object(weights, "memory_sample", return_value=(4096, 3200)):
            with worker_slot("f5", self.path, env, 1) as (first, _):
                self.assertEqual(first["AG_MEDIA_WEIGHT_MIB"], "88")
                with self.assertRaisesRegex(RuntimeError, "failed worker"):
                    with worker_slot("f5", self.path, env, 1) as (second, _):
                        self.assertEqual(second["AG_MEDIA_WEIGHT_MIB"], "80")
                        raise RuntimeError("failed worker")
                with worker_slot("f5", self.path, env, 1) as (retry, _):
                    self.assertEqual(retry["AG_MEDIA_WEIGHT_MIB"], "80")
            self.assertEqual(env["AG_MEDIA_WEIGHT_MIB"], "168")
            self.assertEqual(os.environ["AG_MEDIA_WEIGHT_MIB"], "168")

    def test_f5_and_omni_launchers_share_the_aggregate_limit(self):
        """Observe both subprocess environments while the first worker is alive."""
        f5 = self.checkpoint()
        omni = self.checkpoint(omni=True)
        codec = omni.parent / "audio_tokenizer/model.safetensors"
        codec.parent.mkdir()
        with codec.open("wb") as stream:
            stream.truncate(110 * MIB)
        seen = []

        def launch(command, *, env, **kwargs):
            """Request OmniVoice while the F5 subprocess has a live reservation."""
            seen.append(env["AG_MEDIA_WEIGHT_MIB"])
            if command[-1] == "voice_studio.workers.model_worker":
                commercial_voice.generate("omnivoice", "{}", 1)
            return SimpleNamespace(returncode=0)

        with patch.dict(os.environ, AG_MEDIA_WEIGHT_MIB="200", VOICE_F5_CHECKPOINT=str(f5)), \
                patch.object(weights, "memory_sample", return_value=(4096, 3200)), \
                patch.object(commercial_voice, "model_path", return_value=omni), \
                patch.object(engines.subprocess, "run", launch):
            engines.generate("f5", dict(output="unused", text="Test", language="en"), False)
        self.assertEqual(seen, ["88", "112"])

    def test_wait_resamples_and_charges_deadline(self):
        """Wait for a worker whose runtime would otherwise exhaust available RAM."""
        self.checkpoint()
        waiting = Event()
        condition = synthesis_memory._POOL.changed
        wait = condition.wait

        def signal_wait(timeout):
            """Signal exactly when the second thread is ready to release the lock."""
            waiting.set()
            return wait(timeout)

        def run_second():
            """Return the actual worker allowance once the first slot is released."""
            with worker_slot("f5", self.path, {}, 3) as allocation:
                return allocation

        with patch.object(weights, "memory_sample", return_value=(4096, 2100)) as sample, \
                patch.object(condition, "wait", signal_wait), ThreadPoolExecutor(1) as pool:
            with worker_slot("f5", self.path, {}, 3):
                second = pool.submit(run_second)
                self.assertTrue(waiting.wait(1))
                self.assertFalse(second.done())
                sample.return_value = (4096, 1104)
            env, timeout = second.result(timeout=2)
            self.assertEqual(env["AG_MEDIA_WEIGHT_MIB"], "80")
            self.assertTrue(0 < timeout < 3)

    def test_impossible_or_timed_out_launch_releases_slot(self):
        """Reject impossible requests quickly and never strand a reservation."""
        self.checkpoint()
        with patch.object(weights, "memory_sample", return_value=(4096, 3000)):
            with patch.dict(os.environ, AG_MEDIA_WEIGHT_MIB="71"):
                with self.assertRaisesRegex(ValueError, "72 МиБ"):
                    with worker_slot("f5", self.path, {}, 2):
                        self.fail("unsupported budget")
            with self.assertRaisesRegex(ValueError, "время ожидания"):
                with worker_slot("f5", self.path, {}, 0):
                    self.fail("late launch")
            with worker_slot("f5", self.path, {}, 1) as (env, _):
                self.assertEqual(env["AG_MEDIA_WEIGHT_MIB"], "88")
            with worker_slot("other", None, {"keep": "yes"}, 1) as allocation:
                self.assertEqual(allocation, ({"keep": "yes"}, 1))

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

    def test_full_cpu_maps_once_even_with_spare_memory(self):
        """A generous ceiling should not cause a second copy of the EMA weights."""
        self.checkpoint()
        job = dict(device="cpu", architecture="F5TTS_Base", checkpoint=str(self.path),
                   vocab="", vocoder=None)
        adapter, upstream = Mock(), Mock()
        modules = {"voice_studio.synthesis.f5_windows": SimpleNamespace(WindowedF5=adapter),
                   "f5_tts.api": SimpleNamespace(F5TTS=upstream)}
        with patch.dict(sys.modules, modules), patch.object(weights, "budget_mib", return_value=4096):
            self.assertIs(_f5_engine(job), adapter.return_value)
            plan = adapter.call_args.args[1]
            self.assertEqual((plan.mode, plan.retained), ("full", 3))
            upstream.assert_not_called()
            self.assertIs(_f5_engine(dict(job, device="cuda")), upstream.return_value)
            self.assertIs(_f5_engine(dict(job, checkpoint="model.pt")), upstream.return_value)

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
