"""Check exact OpenCV results and channel-local reuse in pilot geometry."""
import unittest
from unittest.mock import patch

try:
    import cv2
    import numpy as np
except ModuleNotFoundError:
    cv2 = None
else:
    from voice_studio.vision import frame_rhythm as rhythm


@unittest.skipIf(cv2 is None, "requires vision runtime")
class GeometryCpuTests(unittest.TestCase):
    def setUp(self):
        """Construct four evenly spaced UI patches with exact pixel duplicates."""
        self.channel = np.zeros((61, 134), dtype=np.uint8)
        self.seeds = [(16 + 32 * i, 28) for i in range(4)]
        motif = np.random.default_rng(451).integers(0, 256, (13, 13), dtype=np.uint8)
        for x, y in self.seeds:
            self.channel[y-6:y+7, x-6:x+7] = motif

    def test_scratch_is_overwritten_at_every_scale(self):
        """Compare every score with fresh allocations after destructive peak masking."""
        buffers = rhythm._MatchBuffers(self.channel)
        for x in (16, 17, 48):
            patch_pixels = self.channel[22:35, x-6:x+7]
            for size in (11, 13, 15):
                pattern = cv2.resize(patch_pixels, (size, size), interpolation=cv2.INTER_LINEAR)
                baseline = cv2.matchTemplate(self.channel, pattern, cv2.TM_CCOEFF_NORMED)
                scores = buffers.compare(self.channel, patch_pixels, size)
                self.assertTrue(np.shares_memory(scores, buffers.scores))
                np.testing.assert_array_equal(scores, baseline)
                scores.fill(-1)

    def test_tiny_frame_keeps_opencv_shape(self):
        """An enlarged template can be bigger than both frame dimensions."""
        tiny = self.channel[22:35, 10:23]
        pattern = cv2.resize(tiny, (15, 15), interpolation=cv2.INTER_LINEAR)
        baseline = cv2.matchTemplate(tiny, pattern, cv2.TM_CCOEFF_NORMED)
        scores = rhythm._MatchBuffers(tiny).compare(tiny, tiny, 15)
        np.testing.assert_array_equal(scores, baseline)

    def test_duplicate_search_keeps_all_origins(self):
        """Reuse one search without merging separate lattice origins."""
        matches = rhythm.local_matches(self.channel, self.channel[22:35, 10:23], 13)
        covariance = rhythm.normalized_gradient_covariance(self.channel[22:35, 10:23])
        expected = []
        for x, y in self.seeds:
            group = rhythm.repeated_row(matches, np.array([x+.5, y+.5]), 13, covariance)
            self.assertIsNotNone(group)
            expected.append(group)
        with patch.object(rhythm, 'seed_points', return_value=self.seeds), \
             patch.object(cv2, 'matchTemplate', wraps=cv2.matchTemplate) as search:
            groups = rhythm.channel_groups(self.channel, 13)
            self.assertEqual(search.call_count, 3)
            self.assertEqual(len(groups), len(expected))
            for actual, reference in zip(groups, expected):
                self.assertEqual(actual.keys(), reference.keys())
                for key in reference:
                    np.testing.assert_array_equal(actual[key], reference[key])
            self.channel[28, 16] ^= 1
            rhythm.channel_groups(self.channel, 13)
            self.assertEqual(search.call_count, 9)

    def test_low_contrast_skips_buffer_allocation(self):
        """A featureless image needs neither a score array nor a template search."""
        with patch.object(rhythm, 'seed_points', return_value=self.seeds), \
             patch.object(rhythm, '_MatchBuffers') as alloc:
            self.assertEqual(rhythm.channel_groups(np.zeros_like(self.channel), 13), [])
            alloc.assert_not_called()
