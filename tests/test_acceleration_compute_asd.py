"""Light-ASD context reuse and device policy against the pinned model."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from voice_paths import model_path
from voice_studio.core.optional_runtime import runtime_path, runtime_ready


@unittest.skipUnless(runtime_ready("vision") and runtime_ready("light-asd"),
                     "Optional AG Media vision and Light-ASD wheels required")
class ComputeTests(unittest.TestCase):
    """Cover temporal seams, native operator replacements and failure isolation."""

    @classmethod
    def setUpClass(cls):
        """Use the Studio ABI for its native PyTorch and OpenCV modules."""
        paths = [str(runtime_path(name)) for name in ("light-asd", "vision")]
        cls.enterClassContext(patch.object(sys, "path", paths + sys.path))
        import torch
        import numpy as np
        from voice_studio.workers import asd_compute, light_asd_worker
        cls.compute = asd_compute
        cls.worker = light_asd_worker
        cls.np = np
        cls.torch = torch
        cls.model = model_path("vision", "light-asd", "pretrain_AVA_CVPR.model")

    def setUp(self):
        """Keep calibration files, event sinks and overrides isolated."""
        home = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, AG_MEDIA_PILOT="1", AG_MEDIA_PILOT_EVENTS="",
                                     AG_MEDIA_PILOT_HOME=home, AG_MEDIA_ASD_DEVICE="auto"))
        self.home = Path(home)

    def test_schedule(self):
        """Every output position is covered once after stripping each block's halo."""
        for n in (2, 12, 25, 149, 150, 151, 287, 288, 289, 1600):
            valid = []
            for start, end, left, right in self.compute.visual_blocks(n):
                self.assertLessEqual(end - start, 150)
                valid.extend(range(left, right))
            self.assertEqual(valid, list(range(n)))
            for vote in self.compute.windows(n):
                self.assertEqual([x for a, b in vote for x in range(a, b)], valid)

    def test_metal_pool_shapes(self):
        """Workout the MPS pool substitutions even on hosts without Metal."""
        torch = self.torch
        values = torch.randn(2, 3, 5, 6, 8)
        native = torch.nn.MaxPool3d((1, 3, 3), (1, 2, 2), (0, 1, 1))(values)
        self.assertTrue(torch.equal(self.compute.SpatialPool()(values), native))
        planes = values.flatten(0, 1)
        native = torch.nn.AdaptiveMaxPool2d((1, 1))(planes)
        self.assertTrue(torch.equal(self.compute.SpatialMax()(planes), native))
        native = torch.nn.MaxPool3d((1, 1, 3), (1, 1, 2), (0, 0, 1))(planes)
        self.assertTrue(torch.equal(torch.nn.MaxPool2d((1, 3), (1, 2), (0, 1))(planes), native))

    def test_bad_calibration(self):
        """Unapproved, truncated, or stale data must keep original scoring."""
        path = self.home / "asd-profile.json"
        with patch.object(self.compute, "signature", return_value={"host": "now"}):
            for value in ("{", "[]", "null", json.dumps(dict(approved=True, device="mps",
                                                              signature={"host": "old"}))):
                path.write_text(value)
                self.assertIsNone(self.compute.select(None, None, self.model))
            path.write_text(json.dumps(dict(approved=True, device="cpu-shared",
                                            signature={"host": "now"})))
            with patch.object(self.compute, "resident") as resident:
                self.compute.select(None, None, self.model)
                resident.assert_called_once_with(None, None, "cpu", "fp32", False)

    def test_device_failure(self):
        """Return a retry signal and stop using the affected instance."""
        scorer = Mock(failed=False)
        scorer.score.side_effect = RuntimeError("unavailable operator")
        for _ in range(2):
            self.assertIsNone(self.compute.attempt(scorer, None, None))
        scorer.score.assert_called_once()

    def test_parity_and_residency(self):
        """Score real weights with short tails, internal edges and a 150-frame seam."""
        if not self.model.exists():
            self.skipTest("Install the active-speaker checkpoint for parity")
        np = self.np
        rng = np.random.default_rng(42)
        self.addCleanup(self.torch.set_num_threads, self.torch.get_num_threads())
        network, classifier = self.worker.load_model(self.model)
        scorer = self.compute.DeviceScorer(network, classifier, "cpu", "fp32")
        visual = scorer.visual.data_ptr()
        acoustic = scorer.acoustic.data_ptr()
        with self.torch.inference_mode():
            for n in (2, 38, 153):
                video = rng.integers(0, 256, (n, 112, 112), dtype=np.uint8)
                audio = rng.normal(0, 10, (4 * n, 13))
                ref = self.worker.audio_visual_scores(network, classifier, video, audio)
                result = scorer.score(video, audio)
                np.testing.assert_allclose(result, ref, rtol=0, atol=1e-4)
                np.testing.assert_array_equal(result >= 0, ref >= 0)
                self.assertEqual(scorer.visual.data_ptr(), visual)
                self.assertEqual(scorer.acoustic.data_ptr(), acoustic)
