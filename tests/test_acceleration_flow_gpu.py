"""Exercise optional Metal preparation without requiring a Mac for CPU recovery tests."""
import os
import sys
import unittest
from unittest.mock import patch

from voice_studio.core.optional_runtime import runtime_path


class FlowGPU(unittest.TestCase):
    """Check the real detector input contract and safe failures of the native adapter."""

    @classmethod
    def setUpClass(cls):
        """Use the Studio vision runtime for the same lookup table as NanoDet."""
        cls.enterClassContext(patch.object(sys, "path", [str(runtime_path("vision")), *sys.path]))
        try:
            import numpy as np
            from voice_studio import flow_gpu
            from voice_studio.vision import scene_objects
        except ImportError as exc:
            raise unittest.SkipTest(f"Requires Studio vision dependencies: {exc}") from exc
        cls.gpu, cls.so, cls.np = flow_gpu, scene_objects, np

    def setUp(self):
        """A narrow, asymmetric fixture catches mixed-up channels and swapped padding."""
        self.cpu = self.so.DetectorInputScratch()
        self.lut = self.so.PIXEL_LUT
        self.view = self.np.arange(12, dtype=self.np.uint8).reshape(2, 2, 3)
        self.expected = self.cpu.prepare(self.view, 207, 207).copy()

    def test_explicit_cpu_never_loads_library(self):
        """An explicit CPU-only request must take precedence over a stale opt-in."""
        env = dict(AG_MEDIA_FLOW_METAL="1", AG_MEDIA_PILOT="1", AG_MEDIA_PILOT_DEVICE="cpu")
        with patch.dict(os.environ, env), patch.object(self.gpu, "Metal") as native:
            self.assertIs(self.cpu, self.gpu.optional_scratch(self.cpu, self.lut, 416))
            native.assert_not_called()

    def test_missing_library(self):
        """An unavailable accelerator must not block video analysis."""
        env = dict(AG_MEDIA_FLOW_METAL="1", AG_MEDIA_PILOT="1", AG_MEDIA_PILOT_DEVICE="auto")
        with patch.dict(os.environ, env), patch.object(self.gpu, "Metal", side_effect=OSError):
            self.assertIs(self.cpu, self.gpu.optional_scratch(self.cpu, self.lut, 416))

    def test_bad_output_recovers_and_disables_gpu(self):
        """Reject a wrong first result and rewrite the entire caller's output on CPU."""
        class Wrong:
            """Model a GPU that returns a valid buffer with incorrect values."""

            def apply(self, src, dest, lut, left, top):
                """Deliberately corrupt the output like a faulty shader."""
                dest.fill(99)

        candidate = self.gpu.CheckedScratch(self.cpu, self.lut, 416, Wrong())
        dest = self.np.empty_like(self.expected[0])
        self.assertIs(candidate.prepare(self.view, 207, 207, target=dest), dest)
        self.np.testing.assert_array_equal(dest, self.expected[0])
        self.assertIsNone(candidate.metal)

    def test_no_out_of_bounds_call(self):
        """Invalid geometry and unsafe memory views must fail before entering native code."""
        metal = self.gpu.Metal.__new__(self.gpu.Metal)
        dest = self.np.empty_like(self.expected[0])
        lut = self.lut.reshape(256, 3)
        with self.assertRaises(ValueError):
            metal.apply(self.view, dest, lut, 415, 0)
        with self.assertRaises(ValueError):
            metal.apply(self.view, self.np.array(1.0), lut, 0, 0)
        with self.assertRaises(ValueError):
            metal.apply(self.view, dest, lut[1:], 0, 0)
        with self.assertRaises(ValueError):
            metal.apply(self.view, dest[:, ::-1], lut, 0, 0)

    def test_native_when_built(self):
        """Verify two generated specializations and pool reuse on a qualified host."""
        if sys.platform != "darwin" or not self.gpu.LIBRARY.is_file():
            self.skipTest("Run flow_gpu.py --build on a Metal Mac")
        try:
            metal = self.gpu.Metal()
        except OSError as exc:
            self.skipTest(str(exc))
        first = self.gpu.CheckedScratch(self.cpu, self.lut, 416, metal)
        self.np.testing.assert_array_equal(first.prepare(self.view, 207, 207), self.expected)
        self.assertTrue(first.checked)
        before = metal.stats()
        for side in (31, 31):
            dest = self.np.empty((3, side, side), self.np.float32)
            metal.apply(self.view, dest, self.lut.reshape(256, 3), 0, 0)
            expected = self.np.full((side, side, 3), 114, self.np.uint8)
            expected[:2, :2] = self.view
            pixels = self.so.cv2.LUT(expected, self.lut)
            self.np.testing.assert_array_equal(dest, pixels.transpose(2, 0, 1))
        after = metal.stats()
        self.assertGreater(after["hits"], before["hits"])
        self.assertGreaterEqual(after["kernels"], 2)
        self.assertEqual(after["active"], 0)
