"""Check worker-local storage bounds, device selection and completion guarantees."""

from concurrent.futures import ThreadPoolExecutor
import os
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock

from voice_studio import accelerator_pool as gpu
from voice_studio.core.optional_runtime import runtime_path


class PoolTests(unittest.TestCase):
    """Use a real CPU tensor runtime and simulated adapters when hardware is absent."""

    @classmethod
    def setUpClass(cls):
        """Load Torch only for these tests, using Studio's native model runtime."""
        paths = [str(runtime_path(name)) for name in ("light-asd", "vision")]
        with patch.object(sys, "path", [*paths, *sys.path]):
            try:
                import torch
            except (ImportError, OSError) as exc:
                raise unittest.SkipTest("Studio Torch unavailable") from exc
        cls.torch = torch

    def setUp(self):
        """Keep individual routing and optional driver tests independent."""
        self.enterContext(patch.dict(os.environ, AG_MEDIA_PILOT_DEVICE="auto"))
        self.addCleanup(gpu._directml.cache_clear)
        self.pool = gpu.AcceleratorPool(32)
        self.dtype = self.torch.float32

    def test_exact_key_and_lru(self):
        """Keep distinct layouts and evict only the least recently used idle item."""
        with self.pool.lease((2, 2), self.dtype, "cpu") as a:
            a.fill_(9)
        with self.pool.lease((4,), self.dtype, "cpu") as b:
            self.assertIsNot(a, b)
        with self.pool.lease((2, 2), self.dtype, self.torch.device("cpu")) as reused:
            self.assertIs(reused, a)
        with self.pool.lease((2, 2), self.torch.int32, "cpu") as c:
            self.assertIsNot(c, a)
        with self.pool.lease((2, 2), self.dtype, "cpu") as recent:
            self.assertIs(a, recent)
        stats = self.pool.stats()
        self.assertEqual((stats["evictions"], stats["hits"], stats["idle_bytes"]), (1, 2, 32))
        self.pool.clear()
        self.assertEqual(self.pool.stats()["idle_bytes"], 0)

    def test_thread_exclusion(self):
        """Coordinate two leases of the same layout without sharing storage or deadlocking."""
        barrier = threading.Barrier(2, timeout=5)

        def own():
            """Keep the other slot active while the main thread requests an excess lease."""
            with self.pool.lease((4,), self.dtype, "cpu") as b:
                barrier.wait()
                barrier.wait()
                return id(b)

        with ThreadPoolExecutor(max_workers=1) as worker:
            with self.pool.lease((4,), self.dtype, "cpu") as a:
                other = worker.submit(own)
                barrier.wait()
                try:
                    self.assertEqual(self.pool.stats()["active_bytes"], 32)
                    self.pool.clear()
                    with self.assertRaises(RuntimeError):
                        with self.pool.lease((1,), self.dtype, "cpu"):
                            self.fail("Capacity must remain reserved")
                finally:
                    barrier.wait()
                self.assertNotEqual(other.result(), id(a))
        self.assertEqual(self.pool.stats()["refusals"], 1)
        self.assertEqual(self.pool.stats()["active_bytes"], 0)

    def test_errors_discard_and_rollback(self):
        """Release reservations after allocation failure, failed inference or failed fence."""
        with patch.object(self.torch, "empty", side_effect=RuntimeError("memory")):
            with self.assertRaisesRegex(RuntimeError, "memory"):
                with self.pool.lease((8,), self.dtype, "cpu"):
                    self.fail("Allocation was expected to fail")
        with patch.object(gpu, "_finish", side_effect=RuntimeError("fence")) as fence:
            with self.assertRaisesRegex(ValueError, "model"):
                with self.pool.lease((8,), self.dtype, "cpu", synchronized=True):
                    raise ValueError("model")
            with self.assertRaisesRegex(RuntimeError, "fence"):
                with self.pool.lease((8,), self.dtype, "cpu"):
                    pass
            with self.pool.lease((8,), self.dtype, "cpu", synchronized=True):
                pass
            self.assertEqual(fence.call_count, 2)
        stats = self.pool.stats()
        self.assertEqual((stats["discarded"], stats["idle"], stats["active"]), (3, 1, 0))

    def test_mutation_and_limits(self):
        """Reject invalid dimensions and discard tensors whose metadata changed."""
        with self.assertRaises(ValueError):
            with self.pool.lease((0,), self.dtype, "cpu"):
                self.fail("Unexpected zero-size lease")
        with self.pool.lease((8,), self.dtype, "cpu") as data:
            data.resize_(1)
        self.assertEqual(self.pool.stats()["idle"], 0)
        with patch.dict(os.environ, AG_MEDIA_GPU_POOL_MIB="0"):
            self.assertEqual(gpu._budget(), 0)
        with patch.dict(os.environ, AG_MEDIA_GPU_POOL_MIB="invalid"):
            self.assertEqual(gpu._budget(), 64 * 1024**2)

    def test_cuda_selection_and_sync(self):
        """Check ordinal isolation and that synchronization targets the leased CUDA device."""
        cuda = Mock()
        cuda.is_available.return_value = True
        cuda.device_count.return_value = 2
        with patch.object(self.torch, "cuda", cuda):
            first = gpu.resolve_device("cuda")
            second = gpu.resolve_device("cuda:1")
            self.assertNotEqual(first, second)
            self.assertEqual(gpu.resolve_device("cuda:2").type, "cpu")
            with self.assertRaises(RuntimeError):
                gpu.resolve_device("cuda:2", fallback=False)
            gpu._finish(SimpleNamespace(device=second))
            cuda.synchronize.assert_called_once_with(second)
            with patch.dict(os.environ, AG_MEDIA_PILOT_DEVICE="cpu"):
                self.assertEqual(gpu.resolve_device("cuda").type, "cpu")

    def test_directml_selection_and_fence(self):
        """Validate adapter probing and a blocking read on the DirectML storage path."""
        directml = Mock()
        directml.device_count.return_value = 2
        device = self.torch.device("privateuseone:1")
        directml.device.return_value = device
        probe = self.torch.ones(1)
        with patch.dict(sys.modules, torch_directml=directml), patch.object(self.torch, "ones", return_value=probe):
            self.assertEqual(gpu.resolve_device("directml:1", fallback=False), device)
            self.assertEqual(gpu.resolve_device(device, fallback=False), device)
            self.assertEqual(gpu.resolve_device("dml:2").type, "cpu")
            directml.device.assert_called_once_with(1)
            with patch.dict(os.environ, AG_MEDIA_PILOT_DEVICE="cpu"):
                self.assertEqual(gpu.resolve_device(device).type, "cpu")
        storage = Mock(device=device)
        pixel = Mock()
        view = Mock()
        view.__getitem__ = Mock(return_value=pixel)
        storage.reshape.return_value = view
        gpu._finish(storage)
        pixel.cpu.assert_called_once_with()

    def test_driver_absence_and_bad_probe(self):
        """Do not treat an imported but broken DirectML runtime as a usable backend."""
        with patch.dict(sys.modules, torch_directml=None):
            self.assertEqual(gpu.resolve_device("directml").type, "cpu")
        module = Mock()
        module.device_count.return_value = 1
        module.device.return_value = self.torch.device("privateuseone:0")
        with patch.dict(sys.modules, torch_directml=module), \
                patch.object(self.torch, "ones", return_value=self.torch.zeros(1)):
            self.assertEqual(gpu.resolve_device("directml").type, "cpu")

    def test_real_metal(self):
        """Check one dependent read and storage reuse on an available Apple accelerator."""
        if gpu.resolve_device("metal").type != "mps":
            self.skipTest("MPS unavailable")
        with self.pool.lease((4,), self.dtype, "metal") as first:
            first.fill_(3)
        with self.pool.lease((4,), self.dtype, "mps") as second:
            self.assertIs(first, second)
            second.fill_(4)
            self.assertEqual(second.sum().cpu().item(), 16)

    def test_asd_partial_admission(self):
        """Deny the second FP32 input by one byte and verify a clean worker retry signal."""
        import math
        from voice_studio.workers import asd_compute as compute

        visual_bytes = math.prod(compute.VISUAL) * 4
        budget = visual_bytes + math.prod(compute.ACOUSTIC) * 4 - 1
        pool = gpu.AcceleratorPool(budget)
        # Route through the real two-lease protocol using CPU storage on every host.
        scorer = compute.DeviceScorer.__new__(compute.DeviceScorer)
        scorer.device = scorer.head_device = self.torch.device("cpu")
        scorer.dtype = scorer.head_dtype = self.dtype
        scorer.visual = scorer.acoustic = None
        scorer.failed = False
        with patch.object(gpu, "POOL", pool), patch.object(compute.policy, "event") as event:
            self.assertIsNone(compute.attempt(scorer, [None], None))
            self.assertTrue(scorer.failed)
            event.assert_called_once_with("asd_fallback", reason="RuntimeError")
            self.assertIsNone(compute.attempt(scorer, [None], None))
        stats = pool.stats()
        self.assertEqual(stats["peak_bytes"], visual_bytes)
        self.assertEqual((stats["active"], stats["idle"], stats["discarded"], stats["refusals"]), (0, 0, 1, 1))

    def test_hybrid_dependent_read(self):
        """Reuse one Metal visual buffer for two different tracks with the real CPU head."""
        import math
        from voice_paths import model_path
        from voice_studio.core.optional_runtime import runtime_ready

        path = model_path("vision", "light-asd", "pretrain_AVA_CVPR.model")
        if gpu.resolve_device("metal").type != "mps" or not path.is_file() or not runtime_ready("vision"):
            self.skipTest("Requires MPS and the Studio Light-ASD model")
        paths = [str(runtime_path(name)) for name in ("light-asd", "vision")]
        with patch.object(sys, "path", [*paths, *sys.path]):
            import numpy as np
            from voice_studio.workers import asd_compute as compute, light_asd_worker as worker
            self.addCleanup(self.torch.set_num_threads, self.torch.get_num_threads())
            network, classifier = worker.load_model(path)
            model = compute.DeviceScorer(network, classifier, "mps", "fp32", hybrid=True)
            size = math.prod(compute.VISUAL) * 4
            pool = gpu.AcceleratorPool(size)
            rng = np.random.default_rng(54321)
            with patch.object(gpu, "POOL", pool), self.torch.inference_mode():
                for length in (6, 9):
                    frames = rng.integers(0, 256, (length, 112, 112), dtype=np.uint8)
                    audio = rng.normal(0, 10, (4 * length, 13))
                    reference = worker.audio_visual_scores(network, classifier, frames, audio)
                    observed = model.score(frames, audio)
                    np.testing.assert_allclose(observed, reference, rtol=0, atol=1e-4)
                    self.assertEqual(pool.stats()["active_bytes"], 0)
            stats = pool.stats()
            self.assertEqual((stats["peak_bytes"], stats["hits"], stats["misses"]), (size, 1, 1))
