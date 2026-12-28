"""Cover real Studio admission with sparse checkpoints, optional SDK and no model imports."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, time
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from voice_studio import hardware_profile, model_manager
from voice_studio.builtin_mods import manager
from voice_studio.core import container_sdk, memory_budget, synthesis_launch, synthesis_memory, weight_plan
from voice_studio.core.host_limits import MIB
from voice_studio.synthesis import engines, qualification, resident

try:
    from ag_container import launch
except ImportError:
    launch = None


class LegacyTests(TestCase):
    """Keep unsupported distributions and imported providers on their existing policy."""

    def test_old_bundle_never_resolves_an_unrelated_sdk(self):
        """An adjacent SDK lacking launch.py must not pick up a global new one."""
        with TemporaryDirectory() as root, patch.dict(os.environ, AG_MEDIA_PILOT="1"), \
                patch.object(container_sdk, "sdk_root", return_value=Path(root)):
            self.assertIsNone(synthesis_launch.planner())
            with patch.object(weight_plan, "budget_mib", return_value=123):
                self.assertEqual(synthesis_memory.preview("f5", None, None), (123, {}))

    def test_custom_tokenizer_not_in_full_load_forecast(self):
        """A replacement tokenizer invalidates the builtin-only Chatterbox estimate."""
        selections = {"synthesis.tokenizer-resource": "private.model"}
        self.assertIsNone(manager._weight_plan("builtin.chatterbox", {}, selections, None))


class SharedForecastTests(TestCase):
    """Compare a cold catalog read, a new grant and a resident request on one ledger."""

    def setUp(self):
        """
        Create a sparse one-block F5 fixture with 65 MiB of weights including Vocos.
        """
        root = Path(self.enterContext(TemporaryDirectory()))
        self.path = root / "f5.safetensors"
        key = "ema_model.transformer.transformer_blocks.0.weight"
        header = json.dumps({key: dict(dtype="F32", data_offsets=[0, MIB])}).encode()
        with self.path.open("wb") as stream:
            stream.write(len(header).to_bytes(8, "little") + header)
            stream.truncate(stream.tell() + MIB)
        self.enterContext(patch.dict(os.environ, {
            "AG_MEMORY_BUDGET_MIB": "1200", "AG_MEMORY_BUDGET_DIR": str(root),
        }, clear=True))
        self.pool = synthesis_memory._WorkerPool()
        self.enterContext(patch.object(synthesis_memory, "_POOL", self.pool))
        self.enterContext(patch.object(memory_budget, "_free", return_value=8192))
        self.sample = self.enterContext(patch.object(weight_plan, "memory_sample", return_value=(8192, 8192)))
        self.sdk = self.enterContext(patch.object(synthesis_launch, "planner", return_value=None))

    def test_current_grant_and_manual_simulation_use_different_inputs(self):
        """
        Exercise both planners across a new competing grant and its release.
        """
        for sdk in (None, launch) if launch else (None,):
            with self.subTest(sdk=bool(sdk)):
                self.sdk.return_value = sdk
                first = weight_plan.catalog_plan("f5", [self.path])
                self.assertEqual((first["mode"], first["budgetMiB"]), ("full", 176))
                with memory_budget.reserve(200):
                    with self.assertRaisesRegex(ValueError, "65 МиБ, доступно 0 МиБ"):
                        with synthesis_memory.worker_slot("f5", self.path, {}, 1):
                            self.fail("A stale preview allowed an overcommitted worker")
                    blocked = weight_plan.catalog_plan("f5", [self.path])
                    self.assertEqual((blocked["mode"], blocked["reason"]), ("blocked", "memory"))
                    self.assertEqual((blocked["availableMiB"], blocked["budgetMiB"]), (1000, 0))
                    self.assertEqual((blocked["reserveMiB"], blocked["requiredMiB"]), (1024, 1089))
                    self.assertEqual(blocked["budgetSource"], "live")
                    manual = weight_plan.catalog_plan("f5", [self.path], 65)
                    self.assertEqual((manual["mode"], manual["budgetSource"]), ("full", "simulation"))
                    self.assertNotIn("availableMiB", manual)
                    self.assertEqual(memory_budget.available_mib(), 1000)
                self.assertEqual(weight_plan.catalog_plan("f5", [self.path]), first)
                with synthesis_memory.worker_slot("f5", self.path, {}, 1) as (env, _):
                    self.assertEqual((env.slot.amount, env.slot.charge), (65, first["requiredMiB"]))

    def test_live_slots_count_once_and_preview_never_evicts(self):
        """
        Exactly two launches fit. A third must wait, but an existing slot can run.
        """
        os.environ["AG_MEMORY_BUDGET_MIB"] = "2178"
        with synthesis_memory.worker_slot("f5", self.path, {}, 1) as (env, _):
            env.slot.evict_idle = Mock()
            estimate = weight_plan.catalog_plan("f5", [self.path])
            self.assertEqual((estimate["mode"], estimate["budgetMiB"]), ("full", 65))
            with synthesis_memory.worker_slot("f5", self.path, {}, 1):
                self.assertEqual(weight_plan.catalog_plan("f5", [self.path])["mode"], "blocked")
                self.assertEqual(memory_budget.available_mib(), 0)
                env.slot.evict_idle.assert_not_called()
                self.sample.return_value = (8192, 1024)
                self.assertTrue(synthesis_memory.can_reuse("f5", env.slot, 0))
                self.sample.return_value = (8192, 1023)
                self.assertFalse(synthesis_memory.can_reuse("f5", env.slot, 0))
        self.assertFalse(synthesis_memory.can_reuse("f5", env.slot, 0))

    def test_weight_limit_and_unreadable_ledger_block_automatic_launches(self):
        """
        Distinguish a configured weight ceiling from an unreadable shared allowance.
        """
        with patch.dict(os.environ, AG_MEDIA_WEIGHT_MIB="64"):
            limited = weight_plan.catalog_plan("f5", [self.path])
            self.assertEqual((limited["reason"], limited["weightLimitMiB"]), ("weight_limit", 64))
        with patch.dict(os.environ, AG_MEMORY_BUDGET_MIB="bad"):
            plan = weight_plan.catalog_plan("f5", [self.path])
            self.assertEqual((plan["mode"], plan["reason"]), ("blocked", "budget_unavailable"))
            self.assertNotIn("availableMiB", plan)


@skipUnless(launch, "Requires the private launch SDK")
class AutomaticTests(TestCase):
    """Make the host, installed model, and concurrent reservations individually controllable."""

    def setUp(self):
        """Create a checkpoint with three eight-MiB blocks and a 64-MiB F5 vocoder allowance."""
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.root / "model.safetensors"
        header = {}
        for i in range(3):
            key = f"ema_model.transformer.transformer_blocks.{i}.weight"
            header[key] = dict(dtype="F32", data_offsets=[i * 8 * MIB, (i + 1) * 8 * MIB])
        body = json.dumps(header).encode()
        with self.path.open("wb") as stream:
            stream.write(len(body).to_bytes(8, "little") + body)
            stream.truncate(stream.tell() + 24 * MIB)
        self.log = self.root / "launch.events"
        self.enterContext(patch.dict(os.environ, dict(
            AG_MEDIA_PILOT="1", AG_MEDIA_PILOT_HOME=str(self.root), AG_MEDIA_PILOT_EVENTS=str(self.log),
            AG_MEMORY_BUDGET_DIR=str(self.root),
            VOICE_F5_CHECKPOINT=str(self.path), VOICE_CPU_BUDGET="1",
        ), clear=True))
        root = Path(launch.__file__).resolve().parents[1]
        self.enterContext(patch.object(container_sdk, "sdk_root", return_value=root))
        self.assertIs(synthesis_launch.planner(), launch)
        self.pool = synthesis_memory._WorkerPool()
        self.enterContext(patch.object(synthesis_memory, "_POOL", self.pool))
        self.sample = self.enterContext(patch.object(weight_plan, "memory_sample", return_value=(8192, 4096)))
        self.plan = self.enterContext(patch.object(model_manager.MANAGER, "plan",
                                                   return_value=SimpleNamespace(resident_mib=2048)))

    def preview(self):
        """Use the same live catalog helper that enriches installed builtin rows."""
        return weight_plan.catalog_plan("f5", [self.path])

    def test_live_capacity_and_selection(self):
        """Admit exactly one mode at each boundary, without storing job data or raw paths."""
        for free, mode, need, layers in [(1112, "full", 1112, 3), (1104, "staged", 1104, 1),
                                         (1096, "staged", 1096, 0), (1095, "blocked", 1096, 0)]:
            with self.subTest(free=free):
                self.sample.return_value = (8192, free)
                estimate = self.preview()
                self.assertEqual(estimate["mode"], mode)
                self.assertEqual((estimate["requiredMiB"], estimate["retainedLayers"]), (need, layers))
                self.assertEqual(estimate["reserveMiB"], 1024)
                self.assertNotIn(str(self.root), json.dumps(estimate))
                if mode == "blocked":
                    self.assertEqual(estimate["reason"], "memory")
                    continue
                with synthesis_memory.worker_slot("f5", self.path, {}, 1) as (env, _):
                    self.assertEqual(env.slot.charge, need)
                    self.assertEqual(env["OMP_NUM_THREADS"], "1")
                    self.assertTrue(synthesis_memory.adaptive_worker(env))
        self.assertFalse(self.pool.active)

    def test_actual_generation_rechecks_after_catalog_and_refuses_before_process(self):
        """The free-memory sample can change after a fresh, optimistic catalog response."""
        self.assertEqual(self.preview()["mode"], "full")
        self.sample.return_value = (8192, 1095)
        with patch.object(engines, "run_worker") as direct, patch.object(engines.subprocess, "Popen") as spawn:
            with self.assertRaisesRegex(ValueError, "72 МиБ"):
                engines.generate("f5", dict(output="unused", text="private-test", language="en"), False)
            direct.assert_not_called()
            spawn.assert_not_called()
        data = self.log.read_text()
        self.assertNotIn("private-test", data)
        self.assertNotIn(str(self.root), data)
        self.assertIn('"mode": "blocked"', data)
        self.assertFalse(self.pool.active)

    def test_observed_peak_and_aggregate_budget(self):
        """Both planner views charge the live lease and the checkpoint's previous runtime peak."""
        with patch.dict(os.environ, AG_MEDIA_WEIGHT_MIB="168"):
            with synthesis_memory.worker_slot("f5", self.path, {}, 1) as (env, _):
                self.assertEqual(self.preview()["budgetMiB"], 80)
                self.pool.sample(env.slot, 1350)
            self.sample.return_value = (8192, 1342)
            preview = self.preview()
            self.assertEqual((preview["mode"], preview["reserveMiB"]), ("staged", 1262))
            with synthesis_memory.worker_slot("f5", self.path, {}, 1) as (env, _):
                self.assertEqual(env["AG_MEDIA_WEIGHT_MIB"], "80")
                self.assertEqual(env["AG_MEDIA_RUNTIME_RESERVE_MIB"], "1262")
        with patch.dict(os.environ, AG_MEDIA_WEIGHT_MIB="71"):
            self.assertEqual(self.preview()["reason"], "weight_limit")
        with patch.dict(os.environ, AG_MEDIA_ADAPTIVE_MEMORY="0"):
            self.assertEqual(self.preview()["reserveMiB"], 1024)

    def test_warm_reuse_needs_runtime_but_never_double_charges_weights(self):
        """A live snapshot must cover new buffers and respect updated retention and weight caps."""
        with synthesis_memory.worker_slot("f5", self.path, {}, 1) as (env, _):
            self.sample.return_value = (8192, 1024)
            self.assertTrue(synthesis_memory.can_reuse("f5", env.slot, 1112))
            self.assertFalse(synthesis_memory.can_reuse("f5", env.slot, 1111))
            with patch.dict(os.environ, AG_MEDIA_WEIGHT_MIB="87"):
                self.assertFalse(synthesis_memory.can_reuse("f5", env.slot, 1112))
            self.sample.return_value = (8192, 1023)
            self.assertFalse(synthesis_memory.can_reuse("f5", env.slot, 1112))

    def test_qualification_requires_a_matching_exact_winner(self):
        """Ignore sample noise, mismatched assets, budget pressure and expired comparisons."""
        record = dict(signature="fixture", weights=88, peak=1140, exact=True, stamp=time(),
                      control=[900, 1100], warm=[800, 850])
        self.enterContext(patch.object(qualification, "signature", return_value="fixture"))

        def decision(**changes):
            """Load a fresh copy of the local numeric profile with one independent mutation."""
            qualification.profile_path("f5").write_text(json.dumps({**record, **changes}))
            return qualification.read("f5", "python", self.path, {})

        self.assertEqual(decision(), qualification.Retention(88, 1140))
        for patch_fields in (dict(signature="old"), dict(exact=False), dict(peak=-1),
                             dict(stamp=time() - hardware_profile.MAX_AGE - 1), dict(warm=[1]),
                             dict(warm=[float("nan"), 1])):
            self.assertIsNone(decision(**patch_fields))
        self.assertFalse(decision(warm=[980, 990]).charge)
        self.assertFalse(decision(warm=[100], control=[900]).charge)
        self.plan.return_value.resident_mib = 1139
        self.assertFalse(decision().charge)

    def _comparison(self, peak):
        """Use the real selector with a matched, faster warm route for an 88-MiB layout."""
        layout = weight_plan.calibrate("f5", self.path, 0)
        data = dict(weights=88, peak=peak, exact=True, control=[1000, 1100], warm=[750, 800])
        return qualification._winner(launch, "f5", layout, data)

    @skipUnless(os.name == "posix", "Private worker socket")
    def test_measured_peak_stays_reserved_alongside_other_launches(self):
        """Two 1112-MiB pending launches leave room for a 2000-MiB peak only at 4224 MiB."""
        worker = resident._Worker()
        self.addCleanup(worker.close)
        self.enterContext(patch.object(resident, "_identity", return_value=b"fixture"))
        spawn = self.enterContext(patch.object(resident.subprocess, "Popen"))
        exchange = self.enterContext(patch.object(resident, "_exchange", return_value=False))
        measured = self._comparison(2000)
        self.assertEqual(measured.charge, 2000)
        env = {"AG_MEDIA_ADAPTIVE_MEMORY": "0"}
        args = ("f5", "python", self.path, env, {})
        with synthesis_memory.worker_slot("f5", self.path, env, 1), \
                synthesis_memory.worker_slot("f5", self.path, env, 1):
            with self.assertRaisesRegex(ValueError, "ожидания"):
                worker.request(*args, monotonic() + .1, 2000, measured=measured)
            spawn.assert_not_called()
            exchange.assert_not_called()
            self.assertEqual(len(self.pool.active), 2)
        self.sample.return_value = (8192, 4224)

        def confirm(*_):
            """Inspect the live ledger before the acknowledged process is retired."""
            self.assertEqual(worker.slot.reserve, 1912)
            self.assertEqual(sum(slot.charge for slot in self.pool.active), 4224)
            return False

        exchange.side_effect = confirm
        with synthesis_memory.worker_slot("f5", self.path, env, 1), \
                synthesis_memory.worker_slot("f5", self.path, env, 1):
            self.assertTrue(worker.request(*args, monotonic() + 1, 2000, measured=measured))
            self.assertEqual(spawn.call_args.kwargs["env"]["AG_MEDIA_RUNTIME_RESERVE_MIB"], "1912")
        spawn.assert_called_once()
        exchange.assert_called_once()
        self.assertFalse(self.pool.active)

    def test_warm_peak_boundary_excludes_resident_weights_only(self):
        """The prior full peak of 1500 MiB minus live weights requires 1412 additional MiB."""
        measured = self._comparison(1500)
        with synthesis_memory.worker_slot("f5", self.path, {}, 1, measured=measured) as (env, _):
            self.pool.sample(env.slot, 999)
            for free, allowed in ((1024, False), (1411, False), (1412, True)):
                self.sample.return_value = (8192, free)
                self.assertEqual(synthesis_memory.can_reuse("f5", env.slot, 1500), allowed)
                self.assertEqual(env.slot.charge, 1500)
        self.assertFalse(self.pool.active)

    def test_rejected_retention_keeps_floor_for_fresh_worker(self):
        """The resident budget cannot silently turn a measured launch into a cheap one."""
        self.plan.return_value.resident_mib = 1999
        measured = self._comparison(2000)
        self.assertEqual((measured.charge, measured.reserve_mib), (0, 1912))
        self.enterContext(patch.object(qualification, "read", return_value=measured))
        self.enterContext(patch.dict(os.environ, AG_MEDIA_ADAPTIVE_MEMORY="0"))
        direct = self.enterContext(patch.object(engines, "run_worker", return_value=SimpleNamespace(returncode=0)))
        job = dict(output="unused", text="test", language="en")
        self.sample.return_value = (8192, 1983)
        with self.assertRaisesRegex(ValueError, "72 МиБ"):
            engines.generate("f5", dict(job), False)
        direct.assert_not_called()
        self.sample.return_value = (8192, 2000)
        engines.generate("f5", dict(job), False)
        direct.assert_called_once()
        env = direct.call_args.kwargs["env"]
        self.assertEqual((env.slot.amount, env.slot.reserve, env.slot.charge), (88, 1912, 2000))

    @skipUnless(os.name == "posix", "Private worker socket")
    def test_pre_dispatch_fallback_resamples_and_stages_without_losing_peak(self):
        """Memory dropping before transport allows just one fresh, staged generation."""
        measured = self._comparison(2000)
        self.enterContext(patch.object(qualification, "read", return_value=measured))
        self.enterContext(patch.object(resident, "_identity", return_value=b"fixture"))
        exchange = self.enterContext(patch.object(resident, "_exchange"))
        direct = self.enterContext(patch.object(engines, "run_worker", return_value=SimpleNamespace(returncode=0)))

        def fail_start(*_):
            """Simulate pressure during a failed resident startup before any send."""
            self.sample.return_value = (8192, 1992)
            raise OSError("unavailable")

        with patch.object(resident, "worker_command", side_effect=fail_start) as start:
            engines.generate("f5", dict(output="unused", text="test", language="en"), False)
        start.assert_called_once()
        exchange.assert_not_called()
        direct.assert_called_once()
        env = direct.call_args.kwargs["env"]
        self.assertEqual((env["AG_MEDIA_WEIGHT_MIB"], env["AG_MEDIA_RUNTIME_RESERVE_MIB"]), ("80", "1912"))
        self.assertFalse(self.pool.active)

    def test_commercial_one_shot_obeys_the_same_profile_after_opt_out(self):
        """Explicitly disabling reuse does not turn off the OmniVoice working-set check."""
        voice = engines.commercial_voice
        profile = qualification.Retention(88, 1500)
        self.enterContext(patch.object(qualification, "read", return_value=profile))
        self.enterContext(patch.object(voice, "model_path", return_value=self.path))
        self.enterContext(patch.dict(os.environ, AG_MEDIA_RESIDENT_TTS="0"))
        layout = SimpleNamespace(minimum=72, full=88)
        self.enterContext(patch.object(weight_plan, "calibrate", return_value=layout))
        direct = self.enterContext(patch.object(voice, "run_worker", return_value=SimpleNamespace(returncode=0)))
        self.sample.return_value = (8192, 1483)
        with self.assertRaisesRegex(ValueError, "72 МиБ"):
            voice.generate("omnivoice", "{}", 1)
        direct.assert_not_called()
        self.sample.return_value = (8192, 1484)
        voice.generate("omnivoice", "{}", 1)
        direct.assert_called_once()
        slot = direct.call_args.kwargs["env"].slot
        self.assertEqual((slot.amount, slot.reserve), (72, 1412))
        self.assertFalse(self.pool.active)

    @skipUnless(os.name == "posix", "Private worker socket")
    def test_measured_exchange_failure_never_replays(self):
        """A qualified resident losing its reply cannot fall through to a fresh render."""
        measured = self._comparison(1500)
        self.enterContext(patch.object(qualification, "read", return_value=measured))
        self.enterContext(patch.object(resident, "_identity", return_value=b"fixture"))
        self.enterContext(patch.dict(os.environ, AG_MEDIA_ADAPTIVE_MEMORY="0"))
        self.enterContext(patch.object(resident.subprocess, "Popen"))
        direct = self.enterContext(patch.object(engines, "run_worker"))
        with patch.object(resident, "_exchange", side_effect=OSError) as send:
            with self.assertRaisesRegex(ValueError, "не подтвердил"):
                engines.generate("f5", dict(output="unused", text="test", language="en"), False)
        send.assert_called_once()
        direct.assert_not_called()
        self.assertFalse(self.pool.active)
