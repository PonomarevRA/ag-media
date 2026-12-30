"""Check PP-OCR batching with real normalization and a deterministic inference stub."""

import os
from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

if find_spec("rapidocr"):
    import numpy as np
    from rapidocr.ch_ppocr_rec import TextRecognizer

    from voice_studio.vision.rec_memory import recognize_tensors
    from voice_studio.vision.track_lines import LineTracks


def _decode(batch, word_boxes, **kwargs):
    """Recover the crop's label and confidence from its first normalized pixel."""
    lines = []
    for tensor in batch:
        label = round(float(tensor[0, 0, 0] + 1) * 127.5)
        lines.append((chr(label), .95 + label / 10000))
    return lines, None


@skipUnless(find_spec("rapidocr"), "requires the optional PP-OCRv5 runtime")
class RecMemoryTests(TestCase):
    """Verify splitting between normalization and decoding without model files."""

    def setUp(self):
        """Isolate the environment and record each call made by one recognizer."""
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("AG_CONTAINER_REC_COLUMNS", None)
        self.rec = TextRecognizer.__new__(TextRecognizer)
        self.rec.rec_image_shape = (3, 48, 320)
        self.rec.rec_batch_num = 6
        self.rec.session = Mock()
        self.rec.session.infer_argmax.side_effect = lambda batch: batch
        self.rec.postprocess_op = Mock(side_effect=_decode)

    def test_pooled_array_limits_and_oversized_line(self):
        """Use views of the leased array, including a final short chunk."""
        tensors = np.zeros((3, 3, 48, 400), dtype=np.float32)
        ratios = [1, 2, 400 / 48]
        expected = recognize_tensors(self.rec, tensors, ratios, ratios[-1])
        self.assertIs(self.rec.session.infer_argmax.call_args.args[0], tensors)
        for budget, sizes in [(0, [3]), (1200, [3]), (1199, [2, 1]), (399, [1, 1, 1])]:
            with self.subTest(budget=budget):
                os.environ["AG_CONTAINER_REC_COLUMNS"] = str(budget)
                self.rec.session.reset_mock()
                stats = {}
                actual = recognize_tensors(self.rec, tensors, ratios, ratios[-1], stats)
                calls = self.rec.session.infer_argmax.call_args_list
                self.assertEqual(actual, expected)
                self.assertEqual([len(call.args[0]) for call in calls], sizes)
                for call in calls:
                    self.assertTrue(np.shares_memory(tensors, call.args[0]))
                self.assertEqual(stats, dict(rec_calls=len(sizes), rec_splits=len(sizes) - 1,
                                             rec_peak_pixels=max(sizes) * 400))

    def test_track_hit_controls_padding_and_preserves_order(self):
        """After a wide hit, stack only the matching slices of the original misses."""
        images = [np.full((48, width, 3), label, np.uint8)
                  for label, width in [(65, 600), (66, 300), (67, 80), (68, 200)]]
        baseline = LineTracks("exact")
        baseline.read(self.rec, images[:1])
        expected = baseline.read(self.rec, images)
        padded = self.rec.session.infer_argmax.call_args.args[0]

        os.environ["AG_CONTAINER_REC_COLUMNS"] = "1200"
        tracks = LineTracks("exact")
        tracks.read(self.rec, images[:1])
        self.rec.session.reset_mock()
        self.rec.postprocess_op.reset_mock()
        with patch("voice_studio.vision.rec_memory.np.stack", wraps=np.stack) as stack:
            actual = tracks.read(self.rec, images)
        self.assertEqual([len(call.args[0]) for call in stack.call_args_list], [2, 1])
        self.assertEqual(actual.txts, ("A", "B", "C", "D"))
        self.assertEqual(actual.scores, expected.scores)
        calls = self.rec.session.infer_argmax.call_args_list
        np.testing.assert_array_equal(calls[0].args[0], padded[:2])
        np.testing.assert_array_equal(calls[1].args[0], padded[2:])
        decoded = self.rec.postprocess_op.call_args_list
        self.assertEqual([call.kwargs["wh_ratio_list"] for call in decoded],
                         [[80 / 48, 200 / 48], [300 / 48]])
        self.assertEqual([call.kwargs["max_wh_ratio"] for call in decoded], [12.5, 12.5])
        self.assertEqual(tracks.read(self.rec, images).txts, expected.txts)
        self.assertEqual(tracks.stats["hits"], 5)
        self.assertEqual(tracks.stats["batches"], 2)
        self.assertEqual(tracks.stats["rec_calls"], 3)
        self.assertEqual(tracks.stats["rec_splits"], 1)
        self.assertEqual(tracks.stats["rec_peak_pixels"], 1200)

    def test_failed_chunk_invalidates_entire_frame(self):
        """A successful first chunk cannot become a hit after the next call fails."""
        os.environ["AG_CONTAINER_REC_COLUMNS"] = "320"
        tracks = LineTracks("exact")
        images = [np.full((48, 60, 3), label, np.uint8) for label in (65, 66)]
        first = np.zeros((1, 3, 48, 320), np.float32)
        with patch.object(self.rec.session, "infer_argmax", side_effect=[first, RuntimeError]):
            with self.assertRaises(RuntimeError):
                tracks.read(self.rec, images)
        self.assertEqual(tracks.read(self.rec, images).txts, ("A", "B"))
        self.assertEqual(tracks.stats["hits"], 0)
        self.assertEqual(tracks.stats["rec_calls"], 4)
        self.assertEqual(tracks.stats["rec_splits"], 2)

    def test_invalid_budget(self):
        """Reject invalid configuration before the recognizer runs."""
        for value in ("-1", "1.2", "wrong"):
            os.environ["AG_CONTAINER_REC_COLUMNS"] = value
            with self.assertRaisesRegex(ValueError, "AG_CONTAINER_REC_COLUMNS"):
                recognize_tensors(self.rec, np.empty((1, 3, 48, 320)), [1], 320 / 48)
        self.rec.session.infer_argmax.assert_not_called()
