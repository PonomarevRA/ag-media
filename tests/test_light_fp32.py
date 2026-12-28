"""Check voting seams, provider rejection and the opt-in Studio worker route."""
import os
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from voice_paths import model_path
from voice_studio.core.optional_runtime import runtime_path, runtime_ready


@unittest.skipUnless(runtime_ready("vision") and runtime_ready("light-asd"), "Requires Studio Light-ASD wheels")
class LightFP32Tests(unittest.TestCase):
    """Keep native model checks separate from failure simulations."""

    @classmethod
    def setUpClass(cls):
        """Borrow the installed wheels without changing Studio's environment."""
        paths = [str(runtime_path(name)) for name in ("light-asd", "vision")]
        cls.enterClassContext(patch.object(sys, "path", paths + sys.path))
        import numpy as np
        import torch
        from voice_studio.vision import light_fp32
        from voice_studio.workers import light_asd_worker, asd_compute
        cls.fp = light_fp32
        cls.worker = light_asd_worker
        cls.compute = asd_compute
        cls.np = np
        cls.torch = torch
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        """Keep every test independent from pilot profiles and event sinks."""
        self.enterContext(patch.dict(os.environ, AG_MEDIA_PILOT="1", AG_MEDIA_LIGHT_FP32="1",
                                     AG_MEDIA_ASD_DEVICE="cpu-shared", AG_MEDIA_ASD_PRECISION="fp32",
                                     AG_MEDIA_ASD_BATCH="0", AG_DAG_SCORE_THREADS="1", AG_MEDIA_PILOT_EVENTS=""))
        self.event = self.enterContext(patch.object(self.fp.inference_pilot, "event"))
        self.weights = model_path("vision", "light-asd", "pretrain_AVA_CVPR.model")
        self.v = self.np.zeros((25, 112, 112), self.np.uint8)
        self.a = self.np.zeros((100, 13))
        self.encoder = self.fp.Encoder(Mock())
        self.pilot = self.fp.Pilot(None, self.encoder)

    def test_seams(self):
        """A six-frame receptive field must see exactly the requested vote, including tails."""
        torch = self.torch

        def context(clip):
            """Make any missing or leaked context visible at the two extreme kernel offsets."""
            x = torch.as_tensor(clip[:, 0, 0]).float()
            padded = torch.nn.functional.pad(x, (6, 6))
            values = padded[:-12] + x + padded[12:]
            return values.view(1, len(x), 1).expand(-1, -1, 128)

        encoder = SimpleNamespace(predict=context)
        network = SimpleNamespace(forward_visual_frontend=context)
        for n in [*range(25, 76), 149, 150, 151, 276, 320]:
            video = torch.arange(1, n + 1).reshape(-1, 1, 1)
            track = self.fp.Track(encoder, video, network)
            for vote in self.compute.windows(n):
                for start, end in vote:
                    clip = video[start:end]
                    self.assertTrue(torch.equal(track.window(start, end, clip), context(clip)), (n, start, end))

    def test_bad_inputs_never_invoke_provider(self):
        """Short tracks, partial audio and malformed crops use the original route."""
        for v, a in [(self.v[:-1], self.a[:-4]), (self.v, self.a[:-1]), (self.v[:, 1:], self.a),
                     (self.v, self.a + self.np.nan), (self.v.astype(float), self.a)]:
            self.assertEqual(self.pilot.score(v, a, (), None, lambda: 12), 12)
        self.encoder.session.run.assert_not_called()

    def test_invalid_model_or_profile(self):
        """Do not load an unqualified checkpoint, graph, replacement or competing route."""
        with patch.object(self.fp, "_resident") as load:
            for replacement, competing in [(True, False), (False, True)]:
                pilot = self.fp.select(None, None, replacement=replacement, competing=competing)
                self.assertEqual(pilot.reason, "route")
            self.assertEqual(self.fp.select(None, Path(__file__), replacement=False, competing=False).reason,
                             "weights")
            with patch.dict(os.environ, AG_MEDIA_LIGHT_FP32_MODEL=__file__), \
                    patch.object(self.fp.inference_pilot, "digest", side_effect=[self.fp.WEIGHTS, "corrupt"]):
                self.assertEqual(self.fp.select(None, self.weights, replacement=False, competing=False).reason,
                                 "graph")
            load.assert_not_called()

    def test_invalid_embedding_latches_failure(self):
        """Return the original scores and avoid repeating errors on subsequent tracks."""
        self.encoder.session.run.return_value = [self.np.full((1, 25, 128), self.np.nan, self.np.float32)]
        for _ in range(2):
            self.assertEqual(self.pilot.score(self.v, self.a, (), None, lambda: 14), 14)
        self.encoder.session.run.assert_called_once()

    def test_slower_shapes_require_three_comparisons(self):
        """Never infer the performance of exact tiles from a partial final tile."""
        group = (1, False)
        for ratio in (1, 2, 2):
            self.encoder.compare(group, ratio, 1)
        self.assertFalse(self.encoder.slower(group))
        self.encoder.compare(group, 2, 1)
        self.assertTrue(self.encoder.slower(group))
        self.assertFalse(self.encoder.slower((1, True)))

    def test_gate(self):
        """Detect threshold, peak and rounded mean changes even below the logit tolerance."""
        for expected, actual in [([1.], [1.001]), ([-1e-6], [1e-6]), ([1, 1.00001], [1.00001, 1]),
                                 ([1, .20049], [1, .20051])]:
            self.assertFalse(self.fp._matches(self.np.array(expected), self.np.array(actual), [(1, 2)])[0])
        self.encoder.session.run.return_value = [self.np.zeros((1, 25, 128), self.np.float32)]
        reference = self.np.zeros(25)
        result = self.pilot.score(self.v, self.a, (), lambda _: self.np.ones(25), lambda: reference)
        self.assertIs(result, reference)
        self.assertEqual(self.encoder.failed, "quality")
        self.assertTrue(self.event.call_args.kwargs["checked"])

    @unittest.skipUnless(os.getenv("AG_MEDIA_LIGHT_FP32_MODEL"), "Requires qualified local Core ML graph")
    def test_real_worker(self):
        """Score the same two tracks with the switch off, on and in verification mode."""
        from scipy.io import wavfile

        rng = self.np.random.default_rng(87)
        clips = [(rng.integers(0, 256, (n, 112, 112), dtype=self.np.uint8), rng.normal(size=(4*n, 13)))
                 for n in (25, 76)]
        self.enterContext(patch.object(wavfile, "read", return_value=(16000, self.np.zeros(640*76, self.np.int16))))
        self.enterContext(patch.object(self.worker, "model_resource", return_value=self.weights))
        self.enterContext(patch.object(self.worker, "is_replacement", return_value=False))
        self.enterContext(patch.object(self.worker, "summarize", return_value=None))
        args = SimpleNamespace(weights=self.weights, audio=None)
        tracks = [[(i, None) for i in range(len(v))] for v, _ in clips]
        for active, verify in (("0", "0"), ("1", "0"), ("1", "1")):
            self.event.reset_mock()
            with patch.dict(os.environ, AG_MEDIA_LIGHT_FP32=active, AG_MEDIA_LIGHT_FP32_VERIFY=verify), \
                    patch.object(self.worker, "build_features", side_effect=clips):
                scores, _ = self.worker.score_spans(args, self.v, tracks, {1: 1, 2: 2},
                                                    [dict(start_ms=0, end_ms=3040, candidates=[])])
            events = [c.kwargs for c in self.event.call_args_list if c.args[0] == "light_fp32"]
            if active == "0":
                self.assertFalse(events)
                reference = scores
                continue
            self.assertEqual([e["status"] for e in events], ["used", "used"], events)
            self.assertEqual([e["calls"] for e in events], [1, 6])
            if verify == "1":
                self.assertTrue(all(e["checked"] for e in events))
            for index in scores:
                self.assertTrue(self.fp._matches(reference[index], scores[index], ())[0])
