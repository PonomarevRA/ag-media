"""Exercise the opt-in CPU audio cache with the same worker and weights as Studio."""

import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from voice_paths import model_path
from voice_studio.core.optional_runtime import runtime_path, runtime_ready


@unittest.skipUnless(runtime_ready("vision") and runtime_ready("light-asd"),
                     "Optional AG Media vision and Light-ASD wheels required")
class WindowAudioTests(unittest.TestCase):
    """Check exact voting, cache isolation, eviction and resident failure handling."""

    @classmethod
    def setUpClass(cls):
        """Load only the optional local runtime, keeping Torch on a single CPU thread."""
        paths = [str(runtime_path(name)) for name in ("light-asd", "vision")]
        cls.enterClassContext(patch.object(sys, "path", paths + sys.path))
        import numpy as np
        import torch
        from voice_studio.workers import asd_compute, asd_window_audio, light_asd_worker

        cls.torch = torch
        cls.np = np
        cls.compute = asd_compute
        cls.worker = light_asd_worker
        cls.reuse = asd_window_audio
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        """Keep tests off user profiles, external devices and event files."""
        self.enterContext(patch.dict(os.environ, AG_MEDIA_PILOT="1", AG_MEDIA_PILOT_EVENTS="",
                                     AG_MEDIA_ASD_DEVICE="cpu-shared", AG_MEDIA_ASD_PRECISION="fp32",
                                     AG_MEDIA_ASD_BATCH="0", AG_DAG_SCORE_THREADS="1"))

    def test_exact_keys_and_lru(self):
        """One reused buffer with changing bytes must never replay a stale embedding."""
        model = SimpleNamespace(visualEncoder=None, forward_visual_frontend=None,
                                forward_audio_visual_backend=None, forward_audio_frontend=self.torch.clone)
        cache = self.reuse.WindowAudio(model)
        buffer = self.torch.zeros(1, 8, 13)
        for i in range(16):
            output = cache.forward_audio_frontend(buffer.fill_(i))
            self.assertEqual(output[0, 0, 0].item(), i)
        # Touch the oldest entry before insertion. The second entry is now evicted.
        cache.forward_audio_frontend(buffer.zero_())
        cache.forward_audio_frontend(buffer.fill_(16))
        self.assertEqual(cache.forward_audio_frontend(buffer.zero_()).sum().item(), 0)
        cache.forward_audio_frontend(buffer.fill_(1))
        cache.forward_audio_frontend(buffer.view(1, 4, 26))
        self.assertEqual((cache.hits, cache.misses), (2, 19))

    def test_failure_and_scope(self):
        """Requests own their caches while errors still retire the original resident."""
        from voice_studio.vendor.light_asd.Model import ASD_Model
        from voice_studio.vendor.light_asd.loss import lossAV

        resident = self.compute.DeviceScorer(ASD_Model().eval(), lossAV().eval(), "cpu", "fp32")
        route = SimpleNamespace(scorer=resident, device=None)
        model = resident.model
        first = self.reuse.attach_window_audio(route)
        other = SimpleNamespace(scorer=resident, device=None)
        self.assertIsNot(first, self.reuse.attach_window_audio(other))
        self.assertIs(resident.model, model)
        with patch.object(route.scorer, "score", side_effect=RuntimeError("failed")):
            self.assertIsNone(self.compute.attempt(route.scorer, None, None))
        self.assertTrue(resident.failed)
        self.assertTrue(other.scorer.failed)
        self.assertIsNone(self.reuse.attach_window_audio(SimpleNamespace(scorer=resident, device=None)))

    def test_worker_parity_and_opt_out(self):
        """Two different face tracks share three audio windows across the 25-frame seam."""
        from scipy.io import wavfile

        path = model_path("vision", "light-asd", "pretrain_AVA_CVPR.model")
        if not path.exists():
            self.skipTest("Requires the pinned Light-ASD checkpoint")
        worker, np = self.worker, self.np
        network, classifier = worker.load_model(path)
        self.torch.set_num_threads(1)
        rng = np.random.default_rng(91)
        audio = rng.normal(size=(4 * 32, 13))
        clips = [(rng.integers(0, 256, (32, 112, 112), dtype=np.uint8), audio.copy()) for _ in range(2)]
        args = SimpleNamespace(audio=None, weights=path)
        tracks = [[(i, None) for i in range(32)] for _ in range(2)]
        frames = SimpleNamespace(shape=(112, 112))
        self.enterContext(patch.object(wavfile, "read", return_value=(16000, np.zeros(640 * 32, np.int16))))
        self.enterContext(patch.object(worker, "model_resource", return_value=path))
        self.enterContext(patch.object(worker, "load_model", return_value=(network, classifier)))
        self.enterContext(patch.object(worker, "summarize", return_value=None))
        events = self.enterContext(patch.object(worker.inference_pilot, "event"))
        expected = None
        for flag, replaced in (("0", False), ("1", False), ("1", True)):
            os.environ["AG_DAG_ASD_FAST"] = flag
            events.reset_mock()
            with patch.object(worker, "is_replacement", return_value=replaced), \
                    patch.object(worker, "build_features", side_effect=clips):
                spans = [{"start_ms": 0, "end_ms": 1280, "candidates": []}]
                scores, _ = worker.score_spans(args, frames, tracks, {1: 1, 2: 2}, spans)
            hits = [call.kwargs for call in events.call_args_list if call.args[0] == "asd_audio_reuse"]
            active = flag == "1" and not replaced
            self.assertEqual(hits, [{"hits": 3, "misses": 3}] if active else [])
            if expected is None:
                expected = scores
                self.assertFalse(np.array_equal(scores[1], scores[2]))
            for index in (1, 2):
                np.testing.assert_array_equal(scores[index], expected[index])
