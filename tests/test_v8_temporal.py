"""Exercise publication, fallback and clock boundaries independently of a model download."""
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch
import os
import tempfile
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
else:
    from voice_studio.vision import temporal_nano as temporal
    from voice_studio.vision.scene import adaptive


def row(ms, shot=0, **flags):
    """A normal full-frame detector observation."""
    return dict(dict(timeMs=ms, shot=shot, objects=True, sectors=False, ocr=True), **flags)


@skipUnless(cv2 is not None, "Requires the vision runtime")
class RouteTests(TestCase):
    """Use independent detector results so a leaked shadow proposal fails immediately."""

    def setUp(self):
        """Construct a private route with cheap deterministic encoder and tail test doubles."""
        self.image = np.full((80, 96, 3), 77, np.uint8)
        self.encoder = Mock(last_mode="full")
        self.encoder.encode.side_effect = lambda x: x[:, :1, ::4, ::4].copy()
        self.change = Mock()
        self.change.changed.return_value = False
        self.detector = Mock(prepared=[], model_runs=0)
        self.objects = [dict(label="book", score=.75, box=[.1,.2,.3,.4])]
        self.detector.decode_view.return_value = self.objects
        self.detector.detect_resized_view.return_value = self.objects
        self.route = temporal.TemporalRoute("shadow", self.encoder, self.change, False)

    def test_never_publish_flow_or_chain(self):
        """A missing new detection can be measured but must not replace the actual boxes."""
        with patch("voice_studio.vision.flow_transfer.transfer", return_value=[]) as flow:
            for index in range(3):
                self.route.prepare(self.detector, self.image + index, row(index * 40))
                self.assertEqual(self.detector.prepared, [])
        self.assertEqual(flow.call_count, 1)
        self.assertEqual(self.encoder.heads.call_count, 2)
        self.assertEqual(self.route.counts["estimated_diverged"], 1)
        self.assertEqual(self.route.counts["compared"], 3)

    def test_cut_gap_clock_and_edit_veto(self):
        """A new observation is mandatory after a cut, a gap or a positive change score."""
        self.change.changed.return_value = True
        for index, sample in enumerate([row(10), row(12,1), row(600,1), row(500,1), row(530,1)]):
            self.route.prepare(self.detector, self.image + index, sample)
        self.assertEqual(self.change.changed.call_count, 1)
        self.assertEqual(self.route.counts["change_veto"], 1)
        self.assertEqual(self.encoder.heads.call_count, 5)
        self.assertEqual(self.encoder.reset.call_count, 3)

    def test_empty_requires_anchor_and_small_delta(self):
        """No object estimate is permitted only on one hop with a bounded byte difference."""
        self.detector.decode_view.return_value = self.detector.detect_resized_view.return_value = []
        for index, delta in enumerate((0, 4, 5, 6)):
            self.route.prepare(self.detector, self.image + delta, row(index * 40))
        self.assertEqual(self.route.counts["empty_estimate"], 1)
        self.assertEqual(self.encoder.heads.call_count, 3)
        self.assertEqual(self.route.counts["compared"], 4)

    def test_features_exit_returns_independent_results(self):
        """The early exit uses the complete intermediate tensor, not just object similarity."""
        self.route.mode = "features"
        self.encoder.encode.side_effect = None
        self.encoder.encode.return_value = np.ones((1,4), np.float32)
        for index in range(3):
            self.detector.prepared = []
            self.route.prepare(self.detector, self.image + index, row(index * 40))
        self.assertEqual(self.route.counts["exact_exit"], 2)
        self.assertEqual(self.encoder.heads.call_count, 1)
        self.detector.prepared[0][2][0]["box"][0] = 9
        self.assertEqual(self.objects[0]["box"][0], .1)
        self.assertFalse(self.route.disabled)

    def test_bad_output_disables_route(self):
        """Reject an unqualified output and publish the standard result on that frame."""
        self.route.mode = "features"
        self.detector.decode_view.return_value = []
        self.route.prepare(self.detector, self.image, row(0))
        self.assertTrue(self.route.disabled)
        self.assertEqual(self.detector.prepared[0][2], self.objects)
        self.route.prepare(self.detector, self.image, row(1))
        self.encoder.encode.assert_called_once()

    def test_provider_failure(self):
        """An ONNX exception cannot discard any already prepared standard detections."""
        marker = [(self.image, .32, self.objects)]
        self.detector.prepared = marker
        self.encoder.encode.side_effect = RuntimeError("failed provider")
        self.route.prepare(self.detector, self.image, row(0))
        self.assertTrue(self.route.disabled)
        self.assertIs(marker, self.detector.prepared)

    def test_protected(self):
        """Frames carrying explicit UI, sector, transient or calibration evidence stay full."""
        for key in ("peak","sectors","anchor","phase","transientObjectChecks","changeRegions","changeOnly"):
            self.assertFalse(temporal.eligible(row(0, **{key:True}), set()))
        self.assertFalse(temporal.eligible(row(0), {0}))
        self.assertTrue(temporal.eligible(row(0), set()))

    def test_ordered_scheduler(self):
        """A deferred forward does not delete the original observations, even after an error."""
        samples = [row(0), row(40), row(80, peak=True)]
        self.route.mode = "features"
        self.encoder.encode.side_effect = ValueError("provider")
        with tempfile.TemporaryDirectory() as tmp, patch.object(temporal, "open_route", return_value=self.route), \
                patch.dict(os.environ, AG_MEDIA_TEMPORAL="features"), \
                patch.object(adaptive.frame_batch, "batch_width", return_value=1):
            for i in range(3):
                self.assertTrue(cv2.imwrite(str(Path(tmp)/f"{i:04}.jpg"), self.image + i))
            observed = list(adaptive._selected_frames(Path(tmp), {"samples":samples}, self.detector, set(), False, False, True))
        self.assertEqual([item[1] for item in observed], samples)
        self.assertTrue(all(item[1]["objects"] for item in observed))
        self.assertTrue(self.route.disabled)
        self.assertEqual(self.detector.prepared, [])

    def test_threshold_retry_with_equal_features(self):
        """A threshold tie must retry on current pixels even when tail logits are identical."""
        from voice_studio.vision.scene_objects import ObjectDetector, PROPOSAL_SCORE
        self.route.mode = "features"
        self.encoder.encode.side_effect = None
        self.encoder.encode.return_value = np.zeros((1, 4), np.float32)
        near = np.zeros((1, 1, 80), np.float32)
        near[0, 0, 1] = PROPOSAL_SCORE + 1.e-6
        self.encoder.heads.return_value = [near]
        pixels = []

        def actual_retry(data):
            """Record the real normalized input and stop at the OpenCV boundary."""
            pixels.append(data.copy())
            return None

        def decode(outputs, *args, **kwargs):
            """Exercise real graph boundary logic while making the reference result deterministic."""
            if outputs is None:
                return self.objects
            return ObjectDetector.decode_view(self.detector, outputs, *args, **kwargs)

        self.detector.decode_view.side_effect = decode
        self.detector.reference_heads.side_effect = actual_retry
        for index in range(3):
            self.detector.prepared = []
            self.route.prepare(self.detector, self.image + index, row(index * 40))
        self.assertFalse(self.route.disabled)
        self.assertEqual(self.encoder.heads.call_count, 1)
        self.assertEqual(len(pixels), 3)
        self.assertFalse(np.array_equal(pixels[1], pixels[2]))

    def test_rejection_discards_old_views(self):
        """No future observation may reuse proposals produced by a rejected route."""
        for fail in (False, True):
            route = temporal.TemporalRoute("features", self.encoder, None, False)
            self.detector.prepared = []
            self.detector.clear_view_cache.reset_mock()
            self.encoder.heads.side_effect = ValueError("provider") if fail else None
            self.detector.decode_view.return_value = []
            route.prepare(self.detector, self.image, row(0))
            self.assertTrue(route.disabled)
            self.detector.clear_view_cache.assert_called_once()

    def test_shadow_preserves_detector(self):
        """Shadow comparisons without prefetch must not initialize the normal graph provider."""
        self.route.prepare(self.detector, self.image, row(0))
        self.detector.reference_heads.assert_called_once()
        self.detector.detect_resized_view.assert_not_called()
        self.detector.clear_view_cache.assert_not_called()
        self.assertEqual(self.detector.model_runs, 0)

    def test_timing_includes_prefix_and_tail(self):
        """The caller's model timer includes synchronous work done before the first yield."""
        with tempfile.TemporaryDirectory() as tmp, patch.object(temporal, "open_route", return_value=self.route), \
                patch.dict(os.environ, AG_MEDIA_TEMPORAL="shadow"), \
                patch.object(adaptive, "perf_counter", side_effect=[1., 1.1, 2., 2.25]), \
                patch.object(adaptive.frame_batch, "batch_width", return_value=1):
            self.assertTrue(cv2.imwrite(str(Path(tmp)/"0000.jpg"), self.image))
            observed = list(adaptive._selected_frames(Path(tmp), {"samples":[row(0)]}, self.detector,
                                                      set(), False, False, True))
        self.assertAlmostEqual(observed[0][-1], .25)
