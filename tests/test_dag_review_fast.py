"""Check the optional crop review against the full reciprocal search and serial masks."""
import json
from threading import get_ident
from unittest import TestCase, skipIf
from unittest.mock import Mock, patch

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None

if cv2 is not None:
    from voice_studio.vision import object_reconciliation_parts as review
    from voice_studio.vision.scene import review_decode


@skipIf(cv2 is None, "Requires the optional vision runtime")
class ReverseSearch(TestCase):
    """The reverse ratio uses the full train set even for sparse query subsets."""

    def test_sparse_permuted_rows_and_ties(self):
        """Keep original destination indices, reject ambiguous duplicates and preserve order."""
        rng = np.random.default_rng(7)
        second = rng.integers(0, 256, size=(64, 32), dtype=np.uint8)
        selected = [47, 3, 18, 42, 17, 38, 0, 22, 7]
        first = second[selected + [7]]
        expected = list(enumerate(selected[:-1]))
        for flag in ("0", "1"):
            with patch.dict("os.environ", AG_DAG_REVIEW_FAST=flag):
                pairs = review.reciprocal_pairs(first, second)
                self.assertEqual([(p.queryIdx, p.trainIdx) for p in pairs], expected)

    @patch.dict("os.environ", AG_DAG_REVIEW_FAST="1")
    def test_too_few_distinct_destinations(self):
        """Eight forward matches to seven destinations cannot yield eight reciprocal pairs."""
        first = np.arange(8 * 32, dtype=np.uint8).reshape(8, 32)
        second = first.copy()
        first[7] = first[0]
        matcher = Mock(wraps=cv2.BFMatcher(cv2.NORM_HAMMING))
        with patch.object(cv2, "BFMatcher", return_value=matcher):
            self.assertEqual(review.reciprocal_pairs(first, second), [])
        self.assertEqual(matcher.knnMatch.call_count, 1)


@skipIf(cv2 is None, "Requires the optional vision runtime")
class MaskQueue(TestCase):
    """Verify ordered publication, fallback, deadlines and failure propagation."""

    def setUp(self):
        """Use synthetic captures with two simultaneous crops and one unreadable timestamp."""
        self.frames = [{"timeMs": stamp, "objects": [
            {"label": "cup", "box": [x, 0, .5, .5]} for x in (0, .5)]} for stamp in range(8)]
        self.readers = []
        self.enterContext(patch.object(cv2, "VideoCapture", side_effect=self.reader))
        self.enterContext(patch.object(review, "crop_features", return_value=(None, None, None, {"edge": 1})))
        self.enterContext(patch.object(review, "compare_parts", return_value={"inliers": 10, "inlierFraction": .9}))
        self.enterContext(patch.object(review, "compare_foregrounds", return_value={"maskOverlap": .8}))
        self.mask = self.enterContext(patch.object(review, "describe_foreground", return_value=object()))

    def reader(self, source):
        """Remember each private reader so both success and error cleanup can be checked."""
        reader = Mock()
        self.readers.append(reader)
        reader.read.side_effect = lambda: (reader.set.call_args.args[-1] != 3, object())
        return reader

    def run_review(self, flag, width):
        """Exercise the selected lane count without relying on host resources."""
        with patch.dict("os.environ", AG_DAG_REVIEW_FAST=flag), patch.object(review_decode, "width", return_value=width):
            return review.prepare_object_reconciliation("dummy", {"sceneEvidence": {"frames": self.frames}})

    def test_full_serial_equivalence(self):
        """Compare every field and JSON key order for fast, disabled and low-memory modes."""
        threads = set()

        def record_lane(*_):
            """Remember the actual caller of each foreground measurement."""
            threads.add(get_ident())
            return object()

        baseline = self.run_review("0", 1)
        self.assertEqual(baseline["objectReconciliationEvidence"]["foreground"]["attemptedCrops"], 14)
        self.assertNotIn("objectForegroundMatches", baseline["sceneEvidence"]["frames"][0]["objects"][1])
        self.mask.side_effect = record_lane
        for flag, width in (("0", 2), ("1", 1), ("1", 2)):
            threads.clear()
            self.assertEqual(json.dumps(self.run_review(flag, width)), json.dumps(baseline))
            self.assertEqual(len(threads), 1)
            self.assertEqual(get_ident() in threads, flag == "0" or width == 1)
        for reader in self.readers:
            reader.release.assert_called_once()
        self.assertNotIn("objectEdgeProfile", self.frames[0]["objects"][0])

    def test_budget_stops_queued_masks_but_preserves_orb(self):
        """The queue must stop further masks on the first exhausted measurement."""
        self.mask.side_effect = cv2.error
        with patch.object(review, "perf_counter", side_effect=[0, review.FOREGROUND_BUDGET_SECONDS]):
            stats = self.run_review("1", 2)["objectReconciliationEvidence"]
        self.assertEqual(stats["describedCrops"], 14)
        self.assertEqual(stats["foreground"]["attemptedCrops"], 1)
        self.assertEqual(stats["foreground"]["failedCrops"], 1)
        self.assertTrue(stats["foreground"]["timeBudgetReached"])

    def test_final_future_failure_is_visible(self):
        """Do not silently publish partial evidence when the last pending crop fails."""
        self.mask.side_effect = [None] * 13 + [ValueError("failed crop")]
        with self.assertRaisesRegex(ValueError, "failed crop"):
            self.run_review("1", 2)
        for reader in self.readers:
            reader.release.assert_called_once()
