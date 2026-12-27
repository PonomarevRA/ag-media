"""Exercise real launch boundaries with small synthetic budgets, no model downloads."""
import os
import runpy
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

from voice_studio import graph_service, model_manager
from voice_studio.core import inference_memory, memory_budget, synthesis_memory, weight_plan
from voice_studio.core.worker_process import worker_command
from voice_studio.speech import dialogue_audit_runner, recognition

try:
    from ag_container import Client, memory_budget as sdk
except ImportError:
    sdk = None


class SharedBudgetTests(TestCase):
    """Keep this suite independent of any active user leases or installed weights."""

    def setUp(self):
        """Apply a bounded private directory to both the parent and its child workers."""
        self.root = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, AG_MEMORY_BUDGET_DIR=self.root,
                                     AG_MEMORY_BUDGET_MIB="1550"))
        self.enterContext(patch.object(memory_budget, "_free", return_value=8192))

    def test_real_worker_holds_charge_until_exit(self):
        """An actual standalone embedding subprocess claims before imports, even with no SDK."""
        command = worker_command(sys.executable, "voice_studio.speech.speaker_review", "--embedding-worker")
        env = dict(os.environ, PYTHONPATH="", AG_MEMORY_BUDGET_MIB="300")
        with subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE, env=env) as child:
            try:
                deadline = monotonic() + 5
                while child.poll() is None and memory_budget.available_mib() != 50 and monotonic() < deadline:
                    sleep(.01)
                self.assertEqual(memory_budget.available_mib(), 50)
                with self.assertRaises(memory_budget.MemoryBudgetError):
                    memory_budget.reserve(51)
            finally:
                _, error = child.communicate(timeout=5)
        self.assertEqual(child.returncode, 0, error)
        self.assertEqual(memory_budget.available_mib(), 1550)
        refused = subprocess.run(command, input=b"", capture_output=True, timeout=5,
                                 env=dict(env, AG_MEMORY_BUDGET_MIB="249"))
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn(b"MemoryBudgetError", refused.stderr)

    @skipUnless(sdk, "Optional AG Container SDK")
    def test_sdk_and_studio_interoperate(self):
        """Both independently distributed modules use exactly the same on-disk protocol."""
        self.assertEqual(Path(memory_budget.__file__).read_bytes(), Path(sdk.__file__).read_bytes())
        client = Client(".", backend="docker")
        with inference_memory.worker_reservation("voice_studio.vision.video_scene"):
            self.assertEqual(sdk.available_mib(), 14)
            with patch("ag_container.client.execute") as launch, self.assertRaises(sdk.MemoryBudgetError):
                client.run("/bin/sh", memory_mib=15)
            launch.assert_not_called()
        with sdk.reserve(1000), self.assertRaises(memory_budget.MemoryBudgetError):
            inference_memory.worker_reservation("voice_studio.speech.gigaam_worker")

    def test_tts_stages_and_charges_observed_peak(self):
        """Leave room only for a prefix and working memory, then observe an actual overrun."""
        pool = synthesis_memory._WorkerPool()
        self.enterContext(patch.object(synthesis_memory, "_POOL", pool))
        self.enterContext(patch.object(weight_plan, "memory_sample", return_value=(8192, 8192)))
        self.enterContext(patch.object(weight_plan, "runtime_reserve_mib", return_value=1024))
        self.enterContext(patch.object(weight_plan, "weight_limit_mib", return_value=4096))
        self.enterContext(patch.object(synthesis_memory.synthesis_launch, "planner", return_value=None))
        layout = SimpleNamespace(minimum=100, full=500)
        with memory_budget.reserve(400):
            with synthesis_memory.worker_slot("f5", __file__, {}, 2, layout=layout) as (env, _):
                self.assertEqual(env["AG_MEDIA_WEIGHT_MIB"], "126")
                self.assertEqual(memory_budget.available_mib(), 0)
                pool.sample(env.slot, 1250)
                self.assertEqual(env.slot.shared.mib, 1250)
            self.assertEqual(memory_budget.available_mib(), 1150)
        with self.assertRaises(memory_budget.MemoryBudgetError):
            with synthesis_memory.worker_slot("coqui", None, {}, 2):
                self.fail("An unprofiled native engine bypassed admission")

    def test_planner_failure_releases_grant(self):
        """An exception between host admission and local publication cannot leak a grant."""
        pool = synthesis_memory._WorkerPool()
        capacity = synthesis_memory.synthesis_launch.Capacity(1550, 4096, 1024)
        with patch.object(synthesis_memory.synthesis_launch, "loading", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                pool._claim((), False, "f5", object(), SimpleNamespace(minimum=100, full=500), capacity)
        self.assertEqual(memory_budget.available_mib(), 1550)
        self.assertFalse(pool.active)

    def test_external_release_wakes_studio_without_a_local_notification(self):
        """An active local worker must not hide a release by another ledger participant."""
        pool = synthesis_memory._WorkerPool()
        waiting = Event()
        wait = pool.changed.wait

        def signal_wait(timeout):
            """Wait without publishing any local slot change."""
            waiting.set()
            return wait(timeout)

        def next_worker():
            """Admit a second local worker while the first remains active."""
            with synthesis_memory.worker_slot("f5", None, {}, 3, layout=layout) as (env, _):
                return env.slot.charge

        self.enterContext(patch.dict(os.environ, AG_MEMORY_BUDGET_MIB="2500"))
        self.enterContext(patch.object(synthesis_memory, "_POOL", pool))
        self.enterContext(patch.object(synthesis_memory.synthesis_launch, "planner", return_value=None))
        self.enterContext(patch.object(weight_plan, "memory_sample", return_value=(8192, 8192)))
        self.enterContext(patch.object(weight_plan, "runtime_reserve_mib", return_value=1024))
        self.enterContext(patch.object(weight_plan, "weight_limit_mib", return_value=4096))
        self.enterContext(patch.object(pool.changed, "wait", signal_wait))
        layout = SimpleNamespace(minimum=100, full=100)
        with ThreadPoolExecutor(1) as workers, synthesis_memory.worker_slot("f5", None, {}, 3, layout=layout):
            with memory_budget.reserve(500):
                future = workers.submit(next_worker)
                self.assertTrue(waiting.wait(1))
            self.assertEqual(future.result(timeout=2), 1124)

    def test_whisper_downgrades_and_refuses_before_spawn(self):
        """Keep ordered single-lane recovery if two complete processes would not fit."""
        jobs = [(Path(str(i)), Path(str(i))) for i in range(5)]
        self.enterContext(patch.object(recognition, "recovery_workers", return_value=2))
        watch = self.enterContext(patch.object(recognition, "watch_whisper_windows"))
        args = (jobs, "ru", ["-mc", "0"], Path("missing.bin"), 4, 30, 1, list, None)
        recognition._stock_whisper(*args)
        self.assertIn("second", watch.call_args.kwargs)
        with memory_budget.reserve(256):
            recognition._stock_whisper(*args)
            self.assertNotIn("second", watch.call_args.kwargs)
        with memory_budget.reserve(800), self.assertRaises(memory_budget.MemoryBudgetError):
            recognition._stock_whisper(*args)
        self.assertEqual(watch.call_count, 2)
        self.assertFalse(recognition.LOCK.locked())
        self.assertEqual(memory_budget.available_mib(), 1550)

    def test_dialogue_and_template_refuse_before_cli(self):
        """Both JSON modes and the bundled provider must respect an exhausted budget."""
        root = Path(self.root)
        wav, model, output = root / "sample.wav", root / "weights.bin", root / "out"
        wav.touch()
        model.touch()
        output.with_suffix(".json").write_text("prior")
        template = Path(graph_service.__file__).parent / "mods/templates/whisper-local/model.py"
        adapter = runpy.run_path(str(template))["run_with_weights"]
        with memory_budget.reserve(1550), patch("subprocess.Popen") as spawn:
            for flag in ("-ojf", "-oj"):
                with self.subTest(flag=flag), self.assertRaises(memory_budget.MemoryBudgetError) as denied:
                    dialogue_audit_runner.decode_json(wav, output, "ru", model, lambda: None,
                                                      threads=1, output_flag=flag)
                self.assertEqual((denied.exception.required_mib, denied.exception.available_mib), (768, 0))
            with self.assertRaises(memory_budget.MemoryBudgetError):
                adapter({"jobs": [(str(wav), "")]}, model)
            spawn.assert_not_called()
        self.assertEqual(output.with_suffix(".json").read_text(), "prior")
        self.assertFalse(recognition.LOCK.locked())

    def test_dialogue_retries_charge_each_launch(self):
        """Run both modes through real subprocesses, forcing the segment-only fallback."""
        root = Path(self.root)
        output = root / "out"
        spawn = subprocess.Popen
        flags = []

        def decoder(command, **kwargs):
            """Simulate a malformed first output without an installed model or shell."""
            self.assertEqual(memory_budget.available_mib(), 1550 - 768)
            flags.append(command[5])
            content = "{" if command[5] == "-ojf" else "{}"
            script = "from pathlib import Path; import sys; Path(sys.argv[1]).write_text(sys.argv[2])"
            return spawn([sys.executable, "-B", "-c", script, str(output) + ".json", content], **kwargs)

        with patch("subprocess.Popen", side_effect=decoder):
            result = dialogue_audit_runner.decode_local(root / "in", output, "ru", root / "model",
                                                       lambda: None, threads=1)
        self.assertEqual(flags, ["-ojf", "-oj"])
        self.assertEqual(result["outputFormat"], "segments-only")
        self.assertEqual(memory_budget.available_mib(), 1550)

    @skipUnless(os.name == "posix", "POSIX planner pipes")
    def test_container_planner_holds_limit_until_reap(self):
        """Check denial, failed spawn, reuse and EOF with actual child pipes."""
        graph = [[2, 4096, 0], [[[], [1, 100, 0], 20]]]
        worker = Path(graph_service.__file__).with_name("task_graph.py")
        args = [sys.executable, "-I", "-B", "-S", "-u", str(worker)]
        for backend, command, mib in (("native", "native_command", 96), ("docker", "command", 160)):
            with self.subTest(backend=backend), patch.dict(os.environ, AG_MEDIA_GRAPH_BACKEND=backend), \
                    patch.object(graph_service, command, return_value=args):
                with memory_budget.reserve(1550), patch("subprocess.Popen") as start:
                    self.assertEqual(graph_service.Planner().plan(graph), ([0], "local"))
                    start.assert_not_called()
                with patch("subprocess.Popen", side_effect=OSError) as start:
                    self.assertEqual(graph_service.Planner().plan(graph), ([0], "local"))
                    start.assert_called_once()
                with patch.object(graph_service, "Thread", side_effect=RuntimeError) as watch:
                    self.assertEqual(graph_service.Planner().plan(graph), ([0], "local"))
                    watch.assert_called_once()
                self.assertEqual(memory_budget.available_mib(), 1550)
                planner = graph_service.Planner()
                self.addCleanup(planner.close)
                for _ in range(2):
                    self.assertEqual(planner.plan(graph), ([0], "ag-container-" + backend))
                    self.assertEqual(memory_budget.available_mib(), 1550 - mib)
                child = planner.child
                planner.close()
                self.assertEqual(child.returncode, 0)
                self.assertEqual(memory_budget.available_mib(), 1550)

    @skipUnless(os.name == "posix", "POSIX planner pipes")
    def test_idle_planner_exit_releases_before_next_request(self):
        """Kill an idle child and recover the entire grant without touching its Planner."""
        graph = [[2, 4096, 0], [[[], [1, 100, 0], 20]]]
        worker = Path(graph_service.__file__).with_name("task_graph.py")
        args = [sys.executable, "-I", "-B", "-S", "-u", str(worker)]
        observer = sdk or memory_budget
        for backend, command, mib in (("native", "native_command", 96), ("docker", "command", 160)):
            with self.subTest(backend=backend), patch.object(graph_service, command, return_value=args), \
                    patch.dict(os.environ, AG_MEDIA_GRAPH_BACKEND=backend, AG_MEMORY_BUDGET_MIB=str(mib)), \
                    closing(graph_service.Planner()) as planner:
                expected = ([0], "ag-container-" + backend)
                self.assertEqual(planner.plan(graph), expected)
                child = planner.child
                self.assertEqual(observer.available_mib(), 0)
                child.kill()
                deadline = monotonic() + 2
                while observer.available_mib() == 0 and monotonic() < deadline:
                    sleep(.01)
                with observer.reserve(mib):
                    self.assertIsNotNone(child.returncode)
                self.assertEqual(planner.plan(graph), expected)
                self.assertIsNot(planner.child, child)
                self.assertEqual(observer.available_mib(), 0)
                planner.close()
                self.assertEqual(observer.available_mib(), mib)

    def test_pressure_turns_off_extra_work(self):
        """Shared pressure disables GPU, preloading and overlapping stages on a large host."""
        with patch.dict(os.environ, AG_MEDIA_PILOT="1"), \
                patch.object(model_manager, "available_mib", return_value=32768), \
                patch.object(model_manager, "host_threads", return_value=16), \
                patch.object(model_manager, "host_memory_mib", return_value=32768):
            plan = model_manager.ModelManager().plan()
            self.assertEqual((plan.overlap, plan.gpu, plan.vision_batch, plan.resident_mib),
                             (False, False, 1, 0))
