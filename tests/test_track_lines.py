"""Verify clip-local recognition using RapidOCR normalization without model files."""

from importlib.util import find_spec
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

if find_spec("rapidocr"):
    import numpy as np
    from rapidocr.ch_ppocr_rec import TextRecInput, TextRecognizer

    from voice_studio.vision.track_lines import LineTracks


def _crop(value, width=100, height=48):
    """Encode a test label as a solid BGR patch."""
    return np.full((height, width, 3), value, dtype=np.uint8)


def _recognizer():
    """Run real pre-processing but label crops by the first pixel instead of ONNX."""
    rec = TextRecognizer.__new__(TextRecognizer)
    rec.rec_batch_num = 3
    rec.rec_image_shape = (3, 48, 320)
    rec.cfg = SimpleNamespace(lang_type="eslav", font_path=None)
    rec.session = Mock()
    rec.session.infer_argmax.side_effect = lambda batch: batch

    def decode(batch, word_boxes, **kwargs):
        """Read ASCII labels from actual normalized data, with adjustable confidence."""
        lines = []
        for image in batch:
            value = round(float(image[0, 0, 0] + 1) * 127.5)
            lines.append((chr(value), rec.score))
        return lines, None

    rec.score = 0.99
    rec.postprocess_op = Mock(side_effect=decode)
    return rec


@skipUnless(find_spec("rapidocr"), "requires the optional PP-OCRv5 runtime")
class TrackLinesTests(TestCase):
    """Exercise REC call suppression, refresh boundaries and baseline ordering."""

    def setUp(self):
        """Start each scenario with fresh recognition counters."""
        self.rec = _recognizer()

    def test_partial_hit_preserves_baseline_width_order_and_scores(self):
        """A reused widest crop still controls the padding of shorter misses."""
        tracks = LineTracks("exact")
        wide = _crop(65, 400)
        tracks.read(self.rec, [wide])
        images = [wide, _crop(66, 120), _crop(67, 60), _crop(68, 450)]
        baseline = _recognizer()
        with patch("rapidocr.ch_ppocr_rec.main.VisRes"):
            expected = baseline(TextRecInput(images))
        result = tracks.read(self.rec, images)
        self.assertEqual(result.txts, expected.txts)
        self.assertEqual(result.scores, expected.scores)
        self.assertEqual(result.word_results, expected.word_results)
        self.assertIs(result.imgs, images)
        self.assertEqual(tracks.stats["hits"], 1)
        self.assertEqual(tracks.stats["batches"], 3)
        self.assertEqual(tracks.stats["lines"], 5)
        original = baseline.session.infer_argmax.call_args_list
        actual = self.rec.session.infer_argmax.call_args_list
        np.testing.assert_array_equal(actual[1].args[0], original[0].args[0][:2])
        np.testing.assert_array_equal(actual[2].args[0], original[1].args[0])
        self.assertEqual(self.rec.postprocess_op.call_args_list[1].kwargs,
                         dict(wh_ratio_list=[60 / 48, 120 / 48], max_wh_ratio=400 / 48))

    def test_reuse_normalized_pixels_only_with_matching_padding(self):
        """Equal normalized inputs share a result across scales until padding changes."""
        tracks = LineTracks("exact")
        tracks.read(self.rec, [_crop(65)])
        tracks.read(self.rec, [_crop(65, 50, 24)])
        self.assertEqual(self.rec.session.infer_argmax.call_count, 1)
        tracks.read(self.rec, [_crop(65), _crop(69, 500)])
        self.assertEqual(self.rec.session.infer_argmax.call_args.args[0].shape, (2, 3, 48, 500))
        self.assertEqual(tracks.stats["hits"], 1)

    def test_stable_uses_original_anchor_and_refreshes_on_drift(self):
        """Successive tiny changes cannot shift the reference away from the last read."""
        tracks = LineTracks("stable")
        labels = [tracks.read(self.rec, [_crop(i)]).txts[0] for i in (65, 66, 68)]
        self.assertEqual(labels, ["A", "A", "D"])
        self.assertEqual(tracks.stats["stable_hits"], 1)
        self.assertEqual(tracks.stats["batches"], 2)

    def test_local_changes_and_digits_refresh_immediately(self):
        """Even one changed digit or a small low-contrast stroke triggers fresh REC."""
        tracks = LineTracks("stable")
        self.assertEqual(tracks.read(self.rec, [_crop(48)]).txts, ("0",))
        self.assertEqual(tracks.read(self.rec, [_crop(49)]).txts, ("1",))
        line = _crop(65, 700)
        tracks.read(self.rec, [line])
        line[20:24, 119:123, 2] += 12
        tracks.read(self.rec, [line])
        line[39, 499, 1] += 50
        tracks.read(self.rec, [line])
        self.assertEqual(tracks.stats["batches"], 5)
        self.assertEqual(tracks.stats["hits"], 0)

    def test_low_scores_duplicates_and_lost_tracks(self):
        """Require a confident anchor and consume it at most once per frame."""
        tracks = LineTracks("exact")
        self.rec.score = 0.5
        tracks.read(self.rec, [_crop(65)])
        self.rec.score = 0.99
        tracks.read(self.rec, [_crop(65)])
        tracks.read(self.rec, [_crop(65), _crop(65)])
        self.assertEqual(tracks.stats["hits"], 1)
        self.assertEqual(tracks.read(self.rec, []).txts, ())
        tracks.read(self.rec, [_crop(65)])
        tracks.read(_recognizer(), [_crop(65)])
        self.assertEqual(tracks.stats["hits"], 1)

    def test_refresh_after_ttl_even_with_exact_hits(self):
        """Periodic refresh counts frames from inference even on a static image."""
        tracks = LineTracks("exact")
        tracks.MAX_AGE = 3
        for _ in range(4):
            tracks.read(self.rec, [_crop(65)])
        self.assertEqual(tracks.stats["hits"], 2)
        self.assertEqual(tracks.stats["batches"], 2)

    def test_retention_limits(self):
        """Cap the number of tracks and bypass oversized tensors independently."""
        tracks = LineTracks("exact")
        tracks.MAX_LINES = 1
        for _ in range(2):
            tracks.read(self.rec, [_crop(65), _crop(66)])
        self.assertEqual(tracks.stats["hits"], 1)
        tracks.MAX_BYTES = 3 * 48 * 320 * 4
        for _ in range(2):
            tracks.read(self.rec, [_crop(67, 321)])
        self.assertEqual(tracks.stats["hits"], 1)

    def test_no_reuse_after_inference_error(self):
        """A failed frame must not expose old or partially updated anchors."""
        tracks = LineTracks("stable")
        tracks.read(self.rec, [_crop(65)])
        with patch.object(self.rec.session, "infer_argmax", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                tracks.read(self.rec, [_crop(65), _crop(90)])
        tracks.read(self.rec, [_crop(65)])
        self.assertEqual(self.rec.session.infer_argmax.call_count, 2)

    def test_bad_crop_breaks_track(self):
        """Keep the input exception and restart recognition after an invalid frame."""
        tracks = LineTracks("exact")
        tracks.read(self.rec, [_crop(65)])
        with self.assertRaises(ZeroDivisionError):
            tracks.read(self.rec, [_crop(65, height=0)])
        tracks.read(self.rec, [_crop(65)])
        self.assertEqual(tracks.stats["hits"], 0)

    def test_ambiguous_stable_matches_require_recognition(self):
        """Two equally plausible anchors must not select a label by crop order."""
        tracks = LineTracks("stable")
        tracks.read(self.rec, [_crop(65), _crop(67)])
        self.assertEqual(tracks.read(self.rec, [_crop(66)]).txts, ("B",))
        self.assertEqual(tracks.stats["hits"], 0)
