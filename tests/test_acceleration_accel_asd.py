"""Exercise Light-ASD temporal repairs, independent voting lanes and GPU input leases."""

import os
import sys
import unittest
from unittest.mock import patch

from voice_paths import model_path
from voice_studio.core.optional_runtime import runtime_path, runtime_ready


@unittest.skipUnless(runtime_ready("vision") and runtime_ready("light-asd"), "Needs the optional vision runtime")
class AccelAsdTests(unittest.TestCase):
    """Cover both sides of the new temporal seams using the real local checkpoint."""

    @classmethod
    def setUpClass(cls):
        """Use the Studio model worker environment for native kernels and matrix math."""
        paths = [str(runtime_path(name)) for name in ("light-asd", "vision")]
        cls.enterClassContext(patch.object(sys, "path", paths + sys.path))
        import numpy as np
        import torch
        from voice_studio.workers import asd_compute, light_asd_worker
        cls.compute = asd_compute
        cls.worker = light_asd_worker
        cls.np = np
        cls.torch = torch
        cls.weights = model_path("vision", "light-asd", "pretrain_AVA_CVPR.model")
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())

    def setUp(self):
        """Disable event output and allow deterministic CPU fallback."""
        self.enterContext(patch.dict(os.environ, AG_MEDIA_PILOT="1", AG_MEDIA_PILOT_EVENTS=""))

    def modules(self):
        """Load the checkpoint only for tests that exercise inference."""
        if not self.weights.is_file():
            self.skipTest("Missing local Light-ASD checkpoint")
        return self.worker.load_model(self.weights)

    def inputs(self, n):
        """Make distinct temporal inputs, including the last quarter-frame acoustic sample."""
        rng = self.np.random.default_rng(n)
        video = rng.integers(0, 256, (n, 112, 112), dtype=self.np.uint8)
        return video, rng.normal(0, 10, (4 * n, 13))

    def test_vote_shapes(self):
        """Every independent window must fit the scratch budget and appear exactly once."""
        for n in range(2, 301):
            schedules = self.compute.windows(n)
            self.assertEqual(len(schedules), 6)
            features = dict.fromkeys(pair for vote in schedules for pair in vote)
            found = []
            for group in self.compute.vote_groups(features, batch=True):
                lengths = {b - a for a, b in group}
                self.assertEqual(len(lengths), 1)
                self.assertLessEqual(lengths.pop() * len(group), self.compute.MAX_FRAMES)
                found.extend(group)
            self.assertCountEqual(found, list(features))

    def test_seams_and_audio(self):
        """Compare every score and decision with full CPU inference at tails and seam resets."""
        modules = self.modules()
        scorer = self.compute.DeviceScorer(*modules, "cpu", "fp32")
        with self.torch.inference_mode():
            for n in (2, 25, 26, 36, 37, 150, 151, 276, 290):
                with self.subTest(n=n):
                    video, audio = self.inputs(n)
                    expected = self.worker.audio_visual_scores(*modules, video, audio)
                    actual = scorer.score(video, audio)
                    self.np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-4)
                    self.np.testing.assert_array_equal(actual >= 0, expected >= 0)
                    self.assertEqual(actual.argmax(), expected.argmax())
                    self.assertEqual(round(actual.mean(), 3), round(expected.mean(), 3))

    def test_pool_pressure(self):
        """Force both leases through the CPU test device and reject the second allocation."""
        scorer = self.compute.DeviceScorer(*self.modules(), "cpu", "fp32")
        scorer.visual = scorer.acoustic = None
        pool = self.compute.accelerator_pool.AcceleratorPool(budget=150 * 112 * 112 * 4)
        with patch.object(self.compute.accelerator_pool, "POOL", pool):
            self.assertIsNone(self.compute.attempt(scorer, *self.inputs(25)))
        self.assertTrue(scorer.failed)
        self.assertEqual(pool.stats()["refusals"], 1)
        self.assertEqual(pool.stats()["active_bytes"], 0)
        self.assertEqual(pool.stats()["idle_bytes"], 0)

    def test_double_lease_and_grouping(self):
        """Exercise accelerator vote grouping on a CPU worker even when no GPU is visible."""
        modules = self.modules()
        reference = self.compute.DeviceScorer(*modules, "cpu", "fp32")
        scorer = self.compute.DeviceScorer(*modules, "cpu", "fp32")
        scorer.visual = scorer.acoustic = None
        pool = self.compute.accelerator_pool.AcceleratorPool()
        original = self.compute.vote_groups
        with patch.object(self.compute.accelerator_pool, "POOL", pool):
            for n in (54, 75):
                inputs = self.inputs(n)
                expected = reference.score(*inputs)
                with patch.object(self.compute, "vote_groups", side_effect=lambda f, batch: original(f, batch=True)):
                    actual = scorer.score(*inputs)
                self.np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-4)
        self.assertEqual(pool.stats()["hits"], 2)
        self.assertEqual(pool.stats()["active_bytes"], 0)

    def test_device_aliases(self):
        """Only advertised adapters and indices may reach the scorer."""
        with patch.object(self.compute, "devices", return_value={"mps": {}, "cuda:1": {}, "directml:0": {}}):
            for option, target in (("cuda:1-hybrid", "cuda:1"), ("metal", "mps"),
                                   ("dml-hybrid", "directml:0"), ("directml:0", "directml:0"),
                                   ("directml:3", None), ("cuda:0", None)):
                self.assertEqual(self.compute.adapter(option), target)

    def test_calibration_aliases(self):
        """Pass real Torch device names to calibration for shared CPU and indexed GPU routes."""
        with patch.object(sys, "path", list(sys.path)):
            from tools import bench_asd

        with patch.object(bench_asd.compute, "DeviceScorer") as scorer:
            for name, device, hybrid in (("cpu-shared", "cpu", False), ("directml:2-hybrid", "directml:2", True)):
                bench_asd.measure((None, None), name, "fp32", [], {}, 1, None)
                scorer.assert_called_with(None, None, device, "fp32", hybrid)
