"""Exercise the cross-component RAM profile with the local CPU runtime."""
import os
from pathlib import Path
from unittest import TestCase, skipUnless
from unittest.mock import patch
from importlib.util import find_spec

from voice_studio.vision import ocr_fallback


class MemoryDispatchTests(TestCase):
    """Prevent the pilot from mixing profiles or silently missing a graph stage."""

    def test_cache_identity(self):
        """Include the memory profile in the OCR cache key even for isolated regions."""
        with patch.dict(os.environ), patch.object(ocr_fallback.track_ocr, 'use_graph', return_value=False):
            os.environ.pop('AG_CONTAINER_ORT_MEMORY', None)
            os.environ.pop('AG_CONTAINER_REC_COLUMNS', None)
            plain = ocr_fallback.pilot_profile()
            os.environ['AG_CONTAINER_ORT_MEMORY'] = 'both'
            ort = ocr_fallback.pilot_profile()
            os.environ['AG_CONTAINER_REC_COLUMNS'] = '2048'
            self.assertEqual(len({plain, ort, ocr_fallback.pilot_profile()}), 3)

    @skipUnless(find_spec("rapidocr"), "requires the managed CPU runtime")
    def test_graph_and_worker(self):
        """Use the real model in CPU mode for two shapes and a padded OCR batch."""
        import numpy as np
        from voice_studio.provision.assets import PP_OCRV5
        from voice_studio.vision.pp_ocr_worker import _model
        from voice_studio.vision.pp_ocr_profiles import _recognize, _pool
        from voice_studio.vision.ocr_reuse import DetectorCache
        if not all(Path(asset.path).is_file() for asset in PP_OCRV5):
            self.skipTest('requires local PP-OCRv5 weights')
        rng = np.random.default_rng(44)
        images = [rng.integers(0,256,(48,w,3),np.uint8) for w in (50,400,120,510,388,87)]
        tensors = [rng.random((1,3,h,w),dtype=np.float32) for h,w in ((224,352),(224,352),(128,288))]
        maps = []
        readings = []
        for policy,limit in [('off',0),('both',1024)]:
            with patch.dict(os.environ, AG_CONTAINER_DELTA_MODE='exact', AG_CONTAINER_ORT_MEMORY=policy,
                            AG_CONTAINER_REC_COLUMNS=str(limit)):
                model = _model()
                graph = DetectorCache(model._load_det_model().session)
                maps.append([graph.run(x) for x in tensors])
                np.testing.assert_array_equal(graph.run(tensors[-1]), maps[-1][-1])
                self.assertEqual(graph.stats["mode"], "reuse")
                rec = model._load_rec_model()
                for obj in (rec, model._load_det_model()):
                    opts = obj.session.session.get_session_options()
                    self.assertEqual(opts.enable_mem_pattern, policy == 'off')
                    self.assertTrue(opts.enable_mem_reuse)
                    self.assertFalse(opts.enable_cpu_mem_arena)
                stats = {}
                decoded = _recognize(rec, _pool(), images, stats)
                readings.append((decoded.txts, decoded.scores))
                self.assertEqual(stats['rec_calls'], 3 if limit else 1)
        for left,right in zip(*maps, strict=True):
            np.testing.assert_array_equal(left,right)
        self.assertEqual(readings[0][0],readings[1][0])
        np.testing.assert_allclose(readings[0][1],readings[1][1],atol=1e-6,rtol=0)

    @skipUnless(find_spec("numpy"), "requires NumPy")
    def test_detector_isolation_and_budget(self):
        """Changing a pixel, resizing, or resetting must cause a fresh inference."""
        from unittest.mock import Mock
        import numpy as np
        from voice_studio.vision.ocr_reuse import DetectorCache

        session = Mock(side_effect=lambda x: x.copy())
        graph = DetectorCache(session, limit=32)
        frame = np.ones((2, 2), dtype=np.float32)
        graph.run(frame).fill(0)
        graph.run(frame).fill(0)
        np.testing.assert_array_equal(graph.run(frame), frame)
        self.assertEqual(session.call_count, 1)
        frame[0, 1] = 2
        np.testing.assert_array_equal(graph.run(frame), frame)
        graph.run(frame.reshape((1, 4)))
        graph.reset()
        graph.run(frame.reshape((1, 4)))
        self.assertEqual(session.call_count, 4)
        large = np.zeros((5, 5), dtype=np.float32)
        graph.run(large)
        graph.run(large)
        self.assertEqual(session.call_count, 6)
        self.assertEqual(graph.stats["mode"], "bypass")
        self.assertIsNone(graph.tensor)
