"""Exercise the private TTS channel and the real slot pool without installing model packages."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import tempfile
from threading import Event, Timer
from time import monotonic, sleep
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from voice_studio.core import synthesis_memory, weight_plan
from voice_studio.core.analysis_cancel import AnalysisCancelled, analysis_cancellation
from voice_studio.synthesis import engines, omnivoice, resident
from voice_studio.workers import resident_tts


def _fixture(fd, model):
    """Stand in for the heavyweight runtime while keeping the worker loop and cleanup code."""
    utils = SimpleNamespace(_ref_audio_cache={}, _ref_text_cache={})
    sys.modules["f5_tts.infer"] = SimpleNamespace(utils_infer=utils)
    loads = 0

    def infer(*, ref_text, gen_text, seed, file_wave, **kwargs):
        """Leave prompt files and caches like upstream and reject any cross-request reuse."""
        if utils._ref_audio_cache or utils._ref_text_cache:
            raise RuntimeError("Previous prompt still cached")
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp:
            utils._ref_audio_cache["file"] = temp.name
            utils._ref_text_cache["text"] = ref_text
        if gen_text == "wait":
            sleep(20)
        if gen_text == "fail":
            raise ValueError(ref_text)
        if gen_text == "stall":
            os._exit(84)
        if gen_text == "crash":
            os._exit(10)
        Path(file_wave).write_text(json.dumps([loads, seed, gen_text, ref_text, temp.name]))

    def load(job):
        """Expose the count of actual engine constructions in this interpreter."""
        nonlocal loads
        loads += 1
        transformer = SimpleNamespace(clear_cache=lambda: None)
        return SimpleNamespace(infer=infer, ema_model=SimpleNamespace(transformer=transformer))

    resident_tts._f5_engine = load
    resident_tts.serve(fd, model)


def _command(python, module, fd, model):
    """Replace only model loading in a real private subprocess."""
    return [sys.executable, "-B", __file__, str(fd), model]


@unittest.skipUnless(os.name == "posix", "POSIX worker channel")
class ResidentTests(unittest.TestCase):
    """Use independent leases and a tiny, valid checkpoint header for every test."""

    def setUp(self):
        """Keep the model, all temporary inputs and the worker pool local to one case."""
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.weights = self.folder / "model.safetensors"
        self.vocab = self.folder / "vocab.txt"
        index = {"ema_model.transformer.transformer_blocks.0.weight": {"dtype": "F32", "data_offsets": [0, 4]}}
        header = json.dumps(index).encode()
        self.weights.write_bytes(len(header).to_bytes(8, "little") + header + bytes(4))
        self.vocab.touch()
        (self.folder / "pytorch_model.bin").touch()
        (self.folder / "config.yaml").touch()
        self.enterContext(patch.dict(os.environ, AG_MEDIA_RESIDENT_TTS="1", VOICE_F5_DEVICE="cpu",
                                     AG_MEDIA_WEIGHT_MIB="65", VOICE_F5_CHECKPOINT=str(self.weights),
                                     VOICE_F5_VOCAB=str(self.vocab), VOICE_F5_PYTHON=sys.executable,
                                     VOICE_F5_ARCHITECTURE="F5TTS_Base", AG_MEDIA_RESIDENT_IDLE_SECONDS="10"))
        self.enterContext(patch.object(engines, "model_path", return_value=self.folder / "pytorch_model.bin"))
        self.enterContext(patch.object(engines, "model_resource", side_effect=lambda _a, _b, p: p))
        self.pool = synthesis_memory._WorkerPool()
        self.enterContext(patch.object(synthesis_memory, "_POOL", self.pool))
        self.enterContext(patch.object(weight_plan, "memory_sample", return_value=(8192, 6000)))
        self.worker = resident._Worker()
        self.enterContext(patch.object(resident, "_WORKER", self.worker))
        self.enterContext(patch.object(resident, "worker_command", _command))
        self.addCleanup(self.worker.close)

    def render(self, seed=1, text="hello", timeout=5):
        """Submit different caller payloads through the public synthesis entry point."""
        output = self.folder / f"{seed}.json"
        job = dict(text=text, language="en", seed=seed, output=str(output), deadline=monotonic() + timeout,
                   references=[dict(path="unused", text=f"prompt-{seed}")])
        engines.generate("f5", job, False)
        if output.exists():
            return json.loads(output.read_text())

    def test_serializes_without_retaining_prompts(self):
        """Simultaneous calls share one engine but receive independent audio and text inputs."""
        self.render(0)
        child = self.worker.child
        with ThreadPoolExecutor(2) as executor:
            results = list(executor.map(self.render, [1, 2]))
        self.assertIs(self.worker.child, child)
        self.assertEqual(len(self.pool.active), 1)
        for seed, result in enumerate(results, 1):
            self.assertEqual(result[:4], [1, seed, "hello", f"prompt-{seed}"])
            self.assertFalse(Path(result[-1]).exists())

    def test_observed_takes_and_failure(self):
        """Count one failed attempt, then a successful take, without exposing job fields."""
        try:
            from ag_container.observed import ObservedQueue
        except ImportError:
            self.skipTest("Optional observed SDK is unavailable")
        from voice_studio import inference_queue

        with patch.dict(os.environ, AG_MEDIA_PILOT="1", AG_MEDIA_OBSERVED_QUEUE="1"), \
                patch.object(inference_queue, "_tts", ObservedQueue(8)):
            with self.assertRaises(ValueError):
                self.render(text="fail")
            self.assertEqual(self.render(seed=2, text="private prompt")[1], 2)
            stats = inference_queue.snapshot()["lanes"]["tts"]
            self.assertEqual((stats["accepted"], stats["failed"], stats["completed"]), (2, 1, 1))
            self.assertNotIn("prompt", json.dumps(stats))

    def test_memory_pressure_releases_only_current_worker(self):
        """A delayed eviction must not stop a replacement after a changed vocabulary."""
        self.render()
        old = self.worker.child
        old_evict = next(iter(self.pool.active)).evict_idle
        self.vocab.write_text("changed")
        self.render(2)
        self.assertIsNotNone(old.poll())
        self.assertFalse(old_evict())
        child = self.worker.child
        with synthesis_memory.worker_slot("f5", self.weights, os.environ, 2):
            self.assertIsNotNone(child.poll())
        self.assertFalse(self.pool.active)

    def test_external_pressure_evicts_before_idle_timeout(self):
        """A competing application can trigger release without another Studio request."""
        with patch.object(resident, "PRESSURE_SECONDS", .1):
            self.render()
            child = self.worker.child
            timer = self.worker.timer
            with patch.object(weight_plan, "memory_sample", return_value=(8192, 512)):
                timer.join(3)
                self.assertIsNotNone(child.poll())
                self.assertFalse(self.pool.active)

    def test_idle_and_explicit_shutdown_release_slot(self):
        """Idle timeout reaps the child without another request, and close is idempotent."""
        with patch.dict(os.environ, AG_MEDIA_RESIDENT_IDLE_SECONDS="0.1"):
            self.render()
            child = self.worker.child
            self.worker.timer.join(3)
            self.assertIsNotNone(child.poll())
            self.assertFalse(self.pool.active)
        self.render(2)
        resident.close()
        resident.close()
        self.assertFalse(self.pool.active)

    def test_failure_redacts_prompt_and_next_take_starts_clean(self):
        """An inference failure must not be replayed or leak a private error message."""
        with self.assertRaises(ValueError) as error:
            self.render(text="fail")
        self.assertNotIn("prompt-1", str(error.exception))
        self.assertFalse(self.pool.active)
        self.assertEqual(self.render(2)[:2], [1, 2])

    def test_timeout_and_cancellation(self):
        """Terminate unresponsive groups on deadline or cancellation, without a retry."""
        with self.assertRaisesRegex(ValueError, "превысила"):
            self.render(text="wait", timeout=.2)
        self.assertFalse(self.pool.active)
        stop = Event()
        timer = Timer(.3, stop.set)
        timer.start()
        self.addCleanup(timer.cancel)
        with analysis_cancellation(stop), self.assertRaises(AnalysisCancelled):
            self.render(2, text="wait")
        self.assertFalse(self.pool.active)

    def test_watchdog_exit_does_not_replay_stalled_take(self):
        """A stuck model cannot consume the remaining deadline by starting over."""
        with patch.object(engines, "run_worker") as direct:
            with self.assertRaisesRegex(ValueError, "зависла"):
                self.render(text="stall")
            direct.assert_not_called()
        self.assertFalse(self.pool.active)

    def test_queue_timeout_does_not_retire_active_worker(self):
        """A waiting caller never cancels the request currently owning the lock."""
        self.render()
        child = self.worker.child
        with self.worker.lock:
            self.assertFalse(self.worker.evict_idle())
            with self.assertRaisesRegex(ValueError, "превысила"):
                self.render(2, timeout=.05)
        self.assertIs(self.worker.child, child)
        self.assertEqual(self.render(3)[:2], [1, 3])

    def test_bad_input_and_changed_budget_do_not_reuse_worker(self):
        """An empty reference transcript and missing local assets keep the original path."""
        self.render()
        child = self.worker.child
        with patch.dict(os.environ, AG_MEDIA_WEIGHT_MIB="96"):
            self.render(2)
        self.assertIsNotNone(child.poll())
        with patch.object(engines, "run_worker", return_value=SimpleNamespace(returncode=0)) as direct:
            engines.generate("f5", dict(output="unused", text="test", language="en", seed=1,
                                        references=[dict(text=" ", path="unused")]), False)
            self.vocab.unlink()
            self.render(3)
            self.assertEqual(direct.call_count, 2)
            self.assertFalse(self.pool.active)

    def test_crash_never_replays_an_unacknowledged_take(self):
        """An EOF after dispatch may follow a completed write. Never launch a second render."""
        with patch.object(engines, "run_worker") as direct:
            with self.assertRaisesRegex(ValueError, "не подтвердил"):
                self.render(text="crash")
            direct.assert_not_called()
            self.assertFalse(self.pool.active)

    def test_startup_failure_and_opt_out_use_one_shot(self):
        """Use a bounded fallback only before dispatch and fully relinquish resources on opt-out."""
        with patch.object(engines, "run_worker", return_value=SimpleNamespace(returncode=0)) as direct:
            with patch.object(resident, "worker_command", side_effect=OSError):
                self.render()
            self.assertEqual(direct.call_count, 1)
            self.assertLess(direct.call_args.kwargs["timeout"], 5)
            self.assertFalse(self.pool.active)
            self.render(2)
            child = self.worker.child
            with patch.dict(os.environ, AG_MEDIA_RESIDENT_TTS="0"):
                self.render(3)
            self.assertEqual(direct.call_count, 2)
            self.assertIsNotNone(child.poll())
            self.assertFalse(self.pool.active)


class OmniReuseTests(unittest.TestCase):
    """Verify the model state contract without a Metal-capable test host."""

    def setUp(self):
        """Simulate MLX initialization, including a random state consumed by the loader."""
        self.mx = SimpleNamespace(random=SimpleNamespace(state=([42],)), set_cache_limit=Mock())
        self.load = Mock(return_value=object())
        self.enterContext(patch.dict(sys.modules, {
            "mlx": SimpleNamespace(core=self.mx), "mlx.core": self.mx,
            "mlx_audio.tts.utils": SimpleNamespace(load_model=self.load),
        }))

    def test_full_restores_rng_and_staged_never_reuses_encoder(self):
        """Protect the original sampling sequence while allowing a fresh reference."""
        with patch.object(weight_plan, "worker_plan", return_value=SimpleNamespace(mode="full")) as plan:
            model, engine, staged = omnivoice._prepare_model(None, True)
            self.assertIsNone(staged)
            self.mx.random.state = ([987],)
            self.assertIs(omnivoice._prepare_model(engine, True)[0], model)
            self.assertEqual(self.mx.random.state, ([42],))
            self.load.assert_called_once()
            plan.return_value = SimpleNamespace(mode="staged")
            _, engine, staged = omnivoice._prepare_model(None, True)
            self.assertIsNone(engine)
            self.assertEqual(staged[1].mode, "staged")
            self.assertTrue(self.load.call_args.kwargs["lazy"])

    def test_seed_is_part_of_omni_identity_but_prompt_is_not(self):
        """Only reuse a saved RNG state for its original initialization seed."""
        weights = Path(__file__)
        job = dict(seed=123, references=[dict(text="first")])
        with patch.object(omnivoice, "ARTIFACTS", {weights.name: None}):
            key = resident._identity("omnivoice", sys.executable, {}, weights, job)
            self.assertIsNotNone(key)
            job["references"] = [dict(text="second")]
            self.assertEqual(key, resident._identity("omnivoice", sys.executable, {}, weights, job))
            job["seed"] = 456
            self.assertNotEqual(key, resident._identity("omnivoice", sys.executable, {}, weights, job))

    def test_unknown_tokenizer_disables_reuse(self):
        """Do not retain an engine when word-level caches cannot be cleared."""
        model = SimpleNamespace(text_tokenizer=object())
        estimator = Mock()
        self.assertFalse(omnivoice._clear_prompt_caches(model, estimator))
        model.text_tokenizer = Mock()
        self.assertTrue(omnivoice._clear_prompt_caches(model, estimator))
        model.text_tokenizer.backend_tokenizer.model._clear_cache.assert_called_once()
        estimator._get_char_weight.cache_clear.assert_called_once()


if __name__ == "__main__":
    _fixture(int(sys.argv[1]), sys.argv[2])
