"""Preserve matte, group tie-breaks and motif order across geometry optimizations."""
from itertools import combinations
import os
import sys
import unittest
from unittest.mock import patch

from voice_studio.core.optional_runtime import runtime_path


class FlowEdges(unittest.TestCase):
    """Use seeded masks and tiny repeated fixtures without private photographs."""

    @classmethod
    def setUpClass(cls):
        """Load the optional native dependencies used by geometry workers."""
        cls.enterClassContext(patch.object(sys, "path", [str(runtime_path("vision")), *sys.path]))
        try:
            import numpy as np
            from voice_studio.vision import frame_geometry, projective_families, frame_rhythm
        except ImportError as exc:
            raise unittest.SkipTest(f"Requires Studio vision dependencies: {exc}") from exc
        cls.np, cls.geometry, cls.families, cls.rhythm = np, frame_geometry, projective_families, frame_rhythm

    def test_exact_matte(self):
        """All channels count, including a saturated blue stripe at exactly 8% width."""
        image = self.np.full((100, 100, 3), 18, self.np.uint8)
        self.assertEqual(self.geometry.content_bounds(image), (0, 0, 100, 100))
        image[10:90, 10:90, 2] = 19
        image[9, 10:17, 0] = 19
        self.assertEqual(self.geometry.content_bounds(image), (10, 10, 90, 90))
        image[9, 17, 0] = 19
        self.assertEqual(self.geometry.content_bounds(image), (10, 9, 90, 90))

    def exhaustive(self, agreement):
        """Independent all-pairs reference preserving the original row-major tie order."""
        groups = {}
        for i, column in enumerate(agreement.T):
            active = set(self.np.flatnonzero(column))
            if active:
                groups[i] = active, [i]
        while True:
            best, chosen = .2, None
            for i, j in combinations(groups, 2):
                x, y = groups[i][0], groups[j][0]
                similarity = len(x & y) / len(x | y)
                if similarity > best:
                    best, chosen = similarity, (i, j)
            if chosen is None:
                break
            i, j = chosen
            x, first = groups[i]
            y, second = groups.pop(j)
            groups[i] = x & y, first + second
        return [(sum(1 << int(i) for i in active), rows) for active, rows in groups.values() if len(rows) >= 4]

    def test_group_order(self):
        """Stale heap entries, empty groups and ties must reproduce all-pairs merges."""
        rng = self.np.random.default_rng(42)
        for rows in (0, 3, 17, 95):
            for probability in (0, .1, .5, .85, 1):
                agreement = rng.random((rows, 25)) < probability
                self.assertEqual(self.families.preference_groups(agreement), self.exhaustive(agreement))

    def test_parallel_exact(self):
        """Parallel work returns luminance before color, including identical-scoring motifs."""
        image = self.np.zeros((130, 180, 3), self.np.uint8)
        for x in range(10, 170, 20):
            image[32:40, x:x + 8] = (120, 25, 217)
        with patch.object(self.rhythm, "parallel_color", return_value=False):
            serial = self.rhythm.find_rhythms(image)
        with patch.object(self.rhythm, "parallel_color", return_value=True):
            parallel = self.rhythm.find_rhythms(image)
        self.assertTrue(serial)
        self.np.testing.assert_equal(serial, parallel)

    def test_small_host_guard(self):
        """A low CPU or memory limit precludes additional workers even on a large host."""
        with patch.dict(os.environ, AG_MEDIA_PILOT="1", AG_MEDIA_PARALLEL_RHYTHM="1", VOICE_CPU_BUDGET="2"):
            self.assertFalse(self.rhythm.parallel_color())
        with patch.dict(os.environ, AG_MEDIA_PILOT="1", AG_MEDIA_PARALLEL_RHYTHM="1", VOICE_MEMORY_MIB="256"):
            self.assertFalse(self.rhythm.parallel_color())

    def test_vote_cache_isolated_and_ordered(self):
        """Suppress nearby parallels by stable support order, even after mutating a returned list."""
        lines = self.np.array([[[0., 0.], [50., 0.]], [[0., .1], [50., .1]], [[0., 0.], [0., 50.]]])
        data = self.families.Directions.measure(lines, self.np.full(3, 50.), self.np.zeros(2), 100.)
        first = data.independent([0, 1, 2])
        self.assertEqual(first, [0, 2])
        first.clear()
        self.assertEqual(data.independent([0, 1, 2]), [0, 2])
        self.assertEqual(data.independent([1, 0, 2]), [1, 2])

    def test_serial_geometry_override(self):
        """Single-worker geometry stays serial on otherwise eligible machines."""
        env = dict(AG_MEDIA_PILOT="1", AG_MEDIA_PARALLEL_RHYTHM="1", VOICE_GEOMETRY_WORKERS="1")
        with patch.dict(os.environ, env):
            self.assertFalse(self.rhythm.parallel_color())
