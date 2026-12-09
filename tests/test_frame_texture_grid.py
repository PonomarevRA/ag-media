"""Verify directed texture evidence, ambiguity and source-coordinate integration."""

from importlib.util import find_spec
from unittest import TestCase, skipUnless


@skipUnless(find_spec("cv2") and find_spec("numpy"), "optional Studio vision runtime")
class FrameTextureGridTests(TestCase):
    def test_equal_mean_patterns_have_different_structure(self):
        """Distinguish a single stripe direction, symmetric checks and flat color."""
        import numpy as np

        from voice_studio.vision.frame_texture_grid import measure_texture_grid

        y, x = np.indices((128, 128))
        patterns = (y // 2, x // 2, (x // 2 + y // 2), np.zeros_like(y))
        expected = (0., -90., None, None)
        for index, (pattern, angle) in enumerate(zip(patterns, expected)):
            with self.subTest(index=index):
                image = (96 + 64 * (pattern % 2)).astype(np.uint8)
                grid = measure_texture_grid(image, [0, 0, 1, 1])
                self.assertEqual((grid["columns"], grid["rows"], len(grid["cells"])), (4, 4, 16))
                for cell in grid["cells"]:
                    self.assertEqual(cell["angleDeg"], angle)
                    self.assertGreaterEqual(cell["coherence"], 0)
                    self.assertLessEqual(cell["coherence"], 1)
                    self.assertGreaterEqual(cell["strength"], 0)
                    self.assertLessEqual(cell["strength"], 1)
                self.assertEqual(grid["cells"][5]["strength"] == 0, index == 3)

    def test_diagonal_is_corrected_for_source_pixel_aspect(self):
        """A decoded 45° tangent becomes about 26.6° in a 2× wider source."""
        import numpy as np

        from voice_studio.vision.frame_texture_grid import measure_texture_grid

        y, x = np.indices((128, 128))
        image = (96 + 64 * (((x - y) // 4) % 2)).astype(np.uint8)
        for scale, expected in (((1, 1), 45), ((2, 1), 26.6)):
            with self.subTest(scale=scale):
                grid = measure_texture_grid(image, [0, 0, 1, 1], pixel_scale=scale)
                self.assertAlmostEqual(grid["cells"][5]["angleDeg"], expected, delta=.1)

    def test_subdivides_only_a_cell_with_mixed_directions(self):
        """Keep uniform rows coarse and retain both directions at a local boundary."""
        import numpy as np
        from voice_studio.vision.frame_texture_grid import measure_texture_grid

        y, x = np.indices((128, 128))
        image = (96 + 64 * ((y // 2) % 2)).astype(np.uint8)
        image[:16, :16] = (96 + 64 * ((x[:16, :16] // 2) % 2)).astype(np.uint8)
        grid = measure_texture_grid(image, [0, 0, 1, 1])
        self.assertEqual([index for index, cell in enumerate(grid["cells"]) if "children" in cell], [0])
        for child, expected in zip(grid["cells"][0]["children"], [-90., 0., 0., 0.], strict=True):
            angle_error = (child["angleDeg"] - expected + 90.) % 180. - 90.
            self.assertAlmostEqual(angle_error, 0., delta=.5)

    def test_scratch_reuse_does_not_mutate_reported_cells(self):
        """A smaller frame rebinds views without reallocating the existing raster buffers."""
        import numpy as np

        from voice_studio.vision.frame_texture_grid import TextureGridScratch, measure_texture_grid

        scratch = TextureGridScratch()
        stripes = np.full((192, 192), 96, np.uint8)
        stripes[::4] = 160
        saved = measure_texture_grid(stripes, [0, 0, 1, 1], scratch=scratch)
        buffers = scratch.tensor_buffers
        measure_texture_grid(stripes[:64, :124] * 0, [0, 0, 1, 1], scratch=scratch)
        self.assertIs(buffers, scratch.tensor_buffers)
        self.assertEqual(saved["cells"][0]["angleDeg"], 0)

    def test_geometry_keeps_letterbox_bounds_and_can_run_baseline(self):
        """Expose the texture grid only on the optional geometry stage and preserve its bounds."""
        import numpy as np

        from voice_studio.vision.frame_geometry import analyze_frame_geometry
        from voice_studio.vision.geometry_track import report_layers

        image = np.zeros((160, 160, 3), dtype=np.uint8)
        image[20:140] = 96
        image[20:140:4] = 160
        baseline = analyze_frame_geometry(image, texture_grid=False)
        analyzed = analyze_frame_geometry(image)
        grid = analyzed.pop("textureGrid")
        self.assertEqual(baseline, analyzed)
        self.assertEqual(grid["bounds"], [0, .125, 1, .75])
        evidence = report_layers([{"timeMs": 8050, "textureGrid": grid}], [], 0, True, False)
        self.assertEqual(evidence["frameGeometry"]["samples"][0]["textureGrid"], grid)
        self.assertNotIn("textureGrid", analyze_frame_geometry(image, geometry=False, rhythm=True))
