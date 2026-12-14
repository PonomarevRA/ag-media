"""Light-ASD worker startup, timestamp preservation and feature reuse."""
from contextlib import closing
import os
from pathlib import Path
import sys
import tempfile
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from voice_paths import model_path
from voice_studio.core.optional_runtime import runtime_path, runtime_ready
from voice_studio.workers import asd_startup


class StartupTests(unittest.TestCase):
    """Admit one speculative import per serial worker with explicit headroom."""

    def setUp(self):
        """Keep startup independent of the host's current pressure."""
        self.enterContext(patch.dict(os.environ, AG_MEDIA_PILOT="1", AG_MEDIA_FLOW_SCHEDULE="1",
                                     AG_MEDIA_ASD_PRELOAD="1", AG_MEDIA_FLOW_FACE_LANES="3",
                                     AG_MEDIA_PILOT_EVENTS=""))
        self.plan = SimpleNamespace(overlap=True, threads=12, resident_mib=6144)
        self.enterContext(patch.object(asd_startup.MANAGER, "plan", return_value=self.plan))
        self.args = SimpleNamespace(prepare="first", spans_ms=[], consume=None, weights=Path(__file__))
        self.worker = self.enterContext(closing(asd_startup.WorkerStartup()))

    def test_budget(self):
        """Reject insufficient cores, disabled overlap and insufficient memory independently."""
        self.assertTrue(asd_startup.can_start(self.plan, 3))
        for key, value in (("overlap", False), ("threads", 11), ("resident_mib", 6143)):
            with patch.object(self.plan, key, value):
                self.assertFalse(asd_startup.can_start(self.plan, 3))
        with patch.dict(os.environ, AG_MEDIA_ASD_PRELOAD="0"):
            self.worker.begin(self.args)
            self.assertIsNone(self.worker.pool)

    def test_prepared(self):
        """A prepared window followed by scoring triggers just one import."""
        with patch.object(asd_startup, "warm_modules") as warm:
            self.worker.begin(self.args)
            self.args.prepare, self.args.consume = None, "first"
            self.args.spans_ms = [{}]
            self.worker.begin(self.args)
            self.worker.finish()
            warm.assert_called_once()
            self.assertIsNone(self.worker.pool)

    def test_normal_and_import_failure(self):
        """Skip silent windows. A later speech request can still start and retire imports."""
        with patch.object(asd_startup, "warm_modules", side_effect=ImportError("optional")) as warm:
            self.args.prepare = None
            self.worker.begin(self.args)
            self.assertIsNone(self.worker.pool)
            self.args.spans_ms = [{}]
            self.worker.begin(self.args)
            self.worker.finish()
            self.assertIsNone(self.worker.future)
            warm.assert_called_once()

    def test_cancel(self):
        """An interrupted preparation must join its thread and skip remaining modules."""
        entered = Event()

        def loading(module):
            """Model one blocking native import that ends upon cancellation."""
            entered.set()
            self.worker.stop.wait(2)

        with patch.object(asd_startup, "import_module", side_effect=loading) as imports:
            self.worker.begin(self.args)
            self.assertTrue(entered.wait(2))
            self.worker.close()
            imports.assert_called_once_with("torch")
            self.assertIsNone(self.worker.pool)


@unittest.skipUnless(runtime_ready("vision") and runtime_ready("light-asd"), "Needs native Light-ASD and vision")
class FeatureTests(unittest.TestCase):
    """Exercise exact audio caching, per-face isolation and a real single-track prediction."""

    @classmethod
    def setUpClass(cls):
        """Use the Studio ABI, restoring import paths after the tests."""
        paths = [str(runtime_path(name)) for name in ("light-asd", "vision")]
        cls.enterClassContext(patch.object(sys, "path", paths + sys.path))
        import numpy as np
        import torch
        from voice_studio.workers import light_asd_worker
        cls.worker = light_asd_worker
        cls.np = np
        cls.torch = torch
        cls.model = model_path("vision", "light-asd", "pretrain_AVA_CVPR.model")

    def setUp(self):
        """Build one 25 fps synthetic proxy, including unobserved frames and edge crops."""
        np = self.np
        rng = np.random.default_rng(42)
        self.samples = rng.integers(-3000, 3000, 640 * 40, dtype=np.int16)
        self.track = [(i, (22 + i, 9, 44, 44)) for i in range(3, 39) if i not in (6, 12)]
        self.frames = self.worker.GrayFrames(self.enterContext(tempfile.TemporaryFile()), 100, 64)
        for _ in range(40):
            self.frames.append(rng.integers(0, 256, (64, 100), dtype=np.uint8))

    def test_audio_scope(self):
        """Verify exact boundaries, bounded eviction and ownership of the audio snapshot."""
        lookup = self.worker.window_mfcc(self.samples)
        self.assertIs(lookup(1, 21), lookup(1, 21))
        self.assertEqual(lookup.cache_info().hits, 1)
        for index in range(10):
            actual = lookup(index, 20)
            self.np.testing.assert_array_equal(actual, self.worker.track_mfcc(self.samples, index, 20))
        self.assertEqual(lookup.cache_info().currsize, 8)
        second = self.worker.window_mfcc(-self.samples)
        self.assertIsNot(lookup(2, 20), second(2, 20))

    def test_face_boundaries(self):
        """Two people with matching time bounds share sound but still use their own pixels."""
        lookup = self.worker.window_mfcc(self.samples)
        left, audio = self.worker.build_features(self.frames, self.track, self.samples, acoustic=lookup)
        other = [(frame, (4, 8, 24, 26)) for frame, _ in self.track]
        right, second = self.worker.build_features(self.frames, other, self.samples, acoustic=lookup)
        self.assertTrue(self.np.shares_memory(audio, second))
        self.assertFalse(self.np.array_equal(left, right))
        self.assertEqual(lookup.cache_info().hits, 1)

    def test_single_track_prediction(self):
        """Compare every score and the highest-scoring representative with fixed CPU weights."""
        if not self.model.is_file():
            self.skipTest("Missing Light-ASD checkpoint")
        self.addCleanup(self.torch.set_num_threads, self.torch.get_num_threads())
        network, classifier = self.worker.load_model(self.model)
        baseline = self.worker.build_features(self.frames, self.track, self.samples)
        lookup = self.worker.window_mfcc(self.samples)
        lookup(3, 39)
        actual = self.worker.build_features(self.frames, self.track, self.samples, acoustic=lookup)
        for expected, observed in zip(baseline, actual):
            self.np.testing.assert_array_equal(expected, observed)
        with self.torch.inference_mode():
            predict = self.worker.audio_visual_scores
            reference = predict(network, classifier, *baseline)
            result = predict(network, classifier, *actual)
        self.np.testing.assert_array_equal(reference, result)
        span = dict(start_ms=240, end_ms=1200)
        self.assertEqual(self.worker.summarize(reference, self.track, span, self.frames),
                         self.worker.summarize(result, self.track, span, self.frames))
