"""Verify independent analysis modes and conservative geometry on known rasters."""

import json
from importlib.util import find_spec
from unittest import TestCase, skipUnless


@skipUnless(find_spec("cv2") and find_spec("numpy"), "optional Studio vision runtime")
class FrameGeometryTests(TestCase):
    def setUp(self):
        """Load optional vision dependencies only when available."""
        import cv2
        import numpy as np

        from voice_studio.vision.frame_geometry import analyze_frame_geometry

        self.cv2 = cv2
        self.np = np
        self.analyze = analyze_frame_geometry

    def test_offscreen_perspective_uses_full_letterboxed_coordinates(self):
        """Converging edges point to a known location outside the original raster."""
        width, height = 400, 360
        frame = self.np.zeros((height, width, 3), self.np.uint8)
        frame[40:320] = 24
        vanishing_x, vanishing_y = 540, 180
        for y in (54, 92, 133, 165, 204, 244, 293):
            end_y = round(y + (vanishing_y - y) * (320 - 5) / (vanishing_x - 5))
            self.cv2.line(frame, (5, y), (320, end_y), (215, 215, 215), 3, self.cv2.LINE_AA)

        result = self.analyze(frame)
        self.assertEqual(result["rhythms"], [])
        self.assertEqual(len(result["vanishingPoints"]), 1)
        point = result["vanishingPoints"][0]
        self.assertAlmostEqual(point["x"], vanishing_x / width, delta=.06)
        self.assertAlmostEqual(point["y"], vanishing_y / height, delta=.035)
        self.assertGreaterEqual(point["support"], 5)
        self.assertLessEqual(point["support"], 8)
        self.assertEqual(point["support"], len(set(point["edgeIndices"])))
        self.assertTrue(all(0 <= i < len(result["edges"]) for i in point["edgeIndices"]))
        self.assertTrue(all(0 <= coordinate <= 1 for edge in result["edges"] for coordinate in edge.values()))
        json.dumps(result, allow_nan=False)

    def test_projective_families_keep_distant_and_infinite_directions(self):
        """Separate a far finite point and a family of image-parallel edges."""
        from voice_studio.vision.frame_geometry import frame_perspective

        width, height = 400, 360
        starts = self.np.column_stack((self.np.full(7, 30.), self.np.arange(54., 355., 50.)))
        target = self.np.array([2400., 180.])
        ends = starts + (target - starts) * 290 / (target[0] - 30)
        ends = [ends, starts + [290, 0]]
        for endpoints, kind in zip(ends, ("finite", "parallel"), strict=True):
            lines = self.np.stack((starts, endpoints), axis=1)
            lengths = self.np.linalg.norm(endpoints - starts, axis=1)
            transform = (self.np.empty((height, width)), self.np.zeros(2), self.np.ones(2),
                         self.np.array([width, height]))
            self.assertEqual(frame_perspective(lines, lengths, *transform, "legacy"), ([], []))
            families, near = frame_perspective(lines, lengths, *transform, "projective")
            self.assertEqual(near, [])
            self.assertEqual(len(families), 1)
            self.assertEqual(families[0]["kind"], kind)
            self.assertEqual(families[0]["support"], 7)
            if kind == "finite":
                self.assertEqual((families[0]["x"], families[0]["y"]), (6., .5))
            else:
                self.assertEqual(families[0]["angleDeg"], 0.)

    def test_mixed_directions_fit_independent_support_in_clutter(self):
        """Recover two finite directions and one parallel family amid random segments."""
        from voice_studio.vision.frame_geometry import frame_perspective

        np = self.np
        random = np.random.default_rng(23)
        centers = [np.array([-.4, .32]), np.array([1.52, .60])]
        size = np.array([640, 400])
        lines = []
        for center in centers:
            starts = random.uniform([135, 75], [495, 325], (8, 2))
            vectors = center * size - starts
            vectors /= np.linalg.norm(vectors, axis=1)[:, None]
            ends = starts + vectors * 90 + random.normal(0, .45, starts.shape)
            lines.extend(np.stack((starts, ends), axis=1))
        starts = np.column_stack((np.linspace(70, 570, 7), random.uniform(75, 260, 7)))
        lines.extend(np.stack((starts, starts + [0, 72]), axis=1))
        starts = random.uniform([60, 60], [540, 320], (12, 2))
        ends = starts + random.uniform(-85, 85, starts.shape)
        lines.extend(np.stack((starts, ends), axis=1))
        lines = np.array(lines)
        lengths = np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1)
        families, _ = frame_perspective(lines, lengths, np.empty((400, 640)), np.zeros(2), np.ones(2),
                                       size, "projective")
        for center in centers:
            self.assertTrue(any(family["kind"] == "finite"
                                and np.linalg.norm(np.array([family["x"], family["y"]]) - center) < .06
                                for family in families), families)
        self.assertTrue(any(family["kind"] == "parallel" and family.get("role") == "scene-vertical"
                            for family in families))
        claimed = [index for family in families for index in family["edgeIndices"]]
        self.assertEqual(len(claimed), len(set(claimed)))

    def test_texture_scratch_reuses_arrays_and_resets_between_frames(self):
        """A second frame clears all previous orientation votes without reallocating its field."""
        from voice_studio.vision.frame_texture import TextureScratch, orientation_field

        source = self.np.random.default_rng(21).integers(0, 256, (433, 719), dtype=self.np.uint8)
        scratch = TextureScratch()
        first = scratch.field(source)
        flat = self.np.full_like(source, 120)
        second = scratch.field(flat)
        reference = orientation_field(flat)
        for old, new, expected in zip(first[:3], second[:3], reference[:3], strict=True):
            self.assertIs(old, new)
            self.np.testing.assert_array_equal(new, expected)
        resized = scratch.field(flat[:, :300])
        self.assertNotEqual(resized[0].shape, second[0].shape)

    def test_texture_turn_requires_three_bands_and_stops_after_missing_evidence(self):
        """Separate a persistent turn while ignoring a one-band false continuation."""
        from math import radians
        from voice_studio.vision.frame_texture import coherent_sections

        angles = [3, 3, 4, 30, 4, -24, -26, -28, None, None, -28]
        rows = [None if angle is None else (index, radians(angle)) for index, angle in enumerate(angles)]
        self.assertEqual([[row[0] for row in section] for section in coherent_sections(rows)],
                         [[0, 1, 2, 4], [5, 6, 7]])

    def test_fence_requires_visible_rails_and_independent_posts(self):
        """Qualify a rail fence while rejecting a pair of unconnected edge fragments."""
        from voice_studio.vision.frame_fences import fence_candidate

        np = self.np
        rails = [[[20, 135], [270, 115]], [[20, 180], [270, 155]]]
        posts = [[[x, 135 - (x - 20) * .08], [x, 180 - (x - 20) * .10]] for x in (39, 98, 161, 224)]
        self.assertIsNone(fence_candidate(np.array(rails + posts[:2]), 240, 400))
        kind, _, _, indices, basis = fence_candidate(np.array(rails + posts), 240, 400)
        self.assertEqual((kind, indices, basis), ("fence", [0, 1, 2, 3, 4, 5], "rails-and-repeated-uprights"))

    def test_rough_enclosure_uses_repeatable_stone_to_grass_boundary(self):
        """Keep the visible masonry strip and discard a flat dark patch beside the same road."""
        from voice_studio.vision.frame_fences import roadside_boundary

        np = self.np
        random = np.random.default_rng(23)
        frame = np.full((240, 500, 3), (48, 85, 56), dtype=np.uint8)
        frame[:115] = (82, 103, 84)
        y, x = np.ogrid[:240, :500]
        wall = (x < 160) & (y >= 116) & (y < 205 - x // 6)
        rough = random.integers(26, 100, size=wall.sum(), dtype=np.uint8)
        frame[wall] = np.column_stack((rough + 5, rough + 1, rough))
        road = np.array([[290, 130], [368, 130], [460, 235], [184, 235]])

        fence = roadside_boundary(frame, road)
        self.assertEqual((fence[0], fence[4]), ("fence", "rough-boundary-beside-road"))
        self.assertLess(fence[1][:, 0].max(), road[:, 0].min())
        frame[wall] = (54, 57, 60)
        self.assertIsNone(roadside_boundary(frame, road))

    def test_two_stone_fences_are_measured_on_opposite_sides_of_the_road(self):
        """Keep both outlines and exclude matching stone texture inside the road."""
        from voice_studio.vision.frame_geometry import reported_surface
        from voice_studio.vision.frame_masonry_contours import roadside_contours, roadside_limits

        np = self.np
        random = np.random.default_rng(32)
        height, width = 240, 500
        frame = np.full((height, width, 3), (40, 77, 49), np.uint8)
        road = np.array([[209, 125], [286, 125], [352, 234], [143, 234]])
        y, x = np.ogrid[:height, :width]
        left_wall = (x < 137) & (y > 113 + x // 10) & (y < 204 - x // 4)
        right_wall = (x > 378) & (y > 119) & (y < 149 + (x - 378) // 2)
        road_texture = (x > 221) & (x < 277) & (y > 145)
        textured = left_wall | right_wall | road_texture
        tones = random.integers(29, 109, size=textured.sum(), dtype=np.uint8)
        frame[textured] = np.column_stack((tones + 9, tones + 2, tones))
        contours = roadside_contours(frame, 139, road)
        self.assertEqual(len(contours), 2)
        left_limit, right_limit = roadside_limits(road, height, width)
        for side, boundary, surface in zip(("left", "right"), (left_limit, right_limit), contours):
            points = surface[1]
            edge = boundary[points[:, 1]]
            inside = points[:, 0] < edge if side == "left" else points[:, 0] > edge
            self.assertTrue(inside.all())
            record = reported_surface(surface, np.zeros(2), np.ones(2), [width, height], [], [])
            self.assertEqual((record["kind"], record["side"]), ("fence", side))
            self.assertTrue(len(record["polygon"]) <= 32)
        frame[right_wall] = (40, 77, 49)
        self.assertEqual(len(roadside_contours(frame, 139, road)), 1)

    def test_temporal_confirmation_keeps_observed_surface_and_rejects_other_material(self):
        """Find a translated planar patch without changing its current measured polygon."""
        from voice_studio.vision.perspective_tracking import corroborate_surfaces

        random = self.np.random.default_rng(23)
        image = random.integers(0, 256, size=(260, 440, 3), dtype=self.np.uint8)
        offset = self.np.float32([[1, 0, 4], [0, 1, -3]])
        translated = self.cv2.warpAffine(image, offset, (440, 260))
        polygon = self.np.array([[.22, .31], [.66, .31], [.66, .70], [.22, .70]])
        next_polygon = polygon + [4 / 440, -3 / 260]
        prior = {"surfaces": [{"kind": "table", "polygon": polygon.tolist()}]}
        current = {"surfaces": [{"kind": "table", "polygon": next_polygon.tolist()}]}
        corroborate_surfaces(image, translated, prior, current, None, None, 1000)
        confirmation = current["surfaces"][0]["confirmation"]
        self.assertGreaterEqual(confirmation["support"], 7)
        self.assertEqual(confirmation["fromMs"], 1000)
        self.assertEqual(current["surfaces"][0]["polygon"], next_polygon.tolist())
        other = {"surfaces": [{"kind": "table", "polygon": next_polygon.tolist()}]}
        corroborate_surfaces(image, self.np.zeros_like(image), prior, other, None, None, 1000)
        self.assertNotIn("confirmation", other["surfaces"][0])

    def test_rhythm_finds_distinct_motifs_and_original_pixel_spacing(self):
        """A rhythmic row yields seven ordered observations with the known pitch."""
        width = 400
        frame = self.np.full((280, width, 3), 52, dtype=self.np.uint8)
        centers = list(range(35, 380, 54))
        for x in centers:
            self.cv2.rectangle(frame, (x - 6, 123), (x + 3, 133), (211, 221, 15), -1)
            self.cv2.circle(frame, (x + 7, 132), 4, (30, 191, 234), -1)
            self.cv2.line(frame, (x - 8, 131), (x + 7, 138), (250, 60, 170), 2)

        larger_frame = self.cv2.resize(frame, None, fx=2, fy=2)
        result = self.analyze(larger_frame, geometry=False, rhythm=True)
        self.assertEqual(result["edges"], [])
        self.assertEqual(result["corners"], [])
        self.assertEqual(result["vanishingPoints"], [])
        row = result["rhythms"][0]
        self.assertEqual(len(row["points"]), len(centers))
        self.assertAlmostEqual(row["stepPx"], 108., delta=3.)
        self.assertAlmostEqual(row["angleDeg"], 0., delta=1.)
        self.assertEqual(len(row["motifBoxes"]), len(centers))
        self.assertLessEqual(row["spacingDeviation"], .15)
        self.assertGreater(row["matchScore"], .8)
        for point, center in zip(row["points"], centers, strict=True):
            self.assertAlmostEqual(point["x"], center / width, delta=.02)
        for (x, y, w, h), point in zip(row["motifBoxes"], row["points"], strict=True):
            self.assertAlmostEqual(x + w / 2, point["x"], delta=.003)
            self.assertAlmostEqual(y + h / 2, point["y"], delta=.003)

    def test_two_matching_motifs_do_not_establish_a_rhythm(self):
        """Correlated observations at only two distinct positions provide insufficient support."""
        frame = self.np.full((280, 400, 3), 52, dtype=self.np.uint8)
        motif = self.np.random.default_rng(71).integers(0, 256, (22, 22, 3), dtype=self.np.uint8)
        frame[100:122, 45:67] = motif
        frame[100:122, 220:242] = motif
        self.assertEqual(self.analyze(frame, geometry=False, rhythm=True)["rhythms"], [])

    def test_isolated_endpoint_does_not_extend_a_dense_row(self):
        """A one-cell gap at the end cannot connect a separate region."""
        from voice_studio.vision.frame_rhythm import best_spacing

        group = best_spacing(self.np.array([0, 24, 48, 72, 120]), self.np.array([.94] * 5), 20)
        self.assertEqual(group[1], 24)
        self.assertEqual(group[2].tolist(), [0, 1, 2, 3])

    def test_curved_contour_does_not_belong_to_a_rhythm(self):
        """Similar patches sliding along a single silhouette do not count as separate motifs."""
        height, width = 270, 420
        frame = self.np.full((height, width, 3), 65, dtype=self.np.uint8)
        x = self.np.arange(width)
        y = 160 + 50 * ((x - 190) / 210)**2 - (x - 190) / 8
        silhouette = self.np.column_stack((x, y))
        shape = self.np.vstack((silhouette, [(width - 1, height - 1), (0, height - 1)])).astype(self.np.int32)
        self.cv2.fillPoly(frame, [shape], (220, 200, 180), lineType=self.cv2.LINE_AA)
        self.assertEqual(self.analyze(frame, geometry=False, rhythm=True)["rhythms"], [])

    def test_blank_noise_and_parallel_edges_provide_no_perspective(self):
        """Only genuine convergence yields a point, with empty results on featureless inputs."""
        blank = self.np.full((280, 400, 3), 128, dtype=self.np.uint8)
        noise = self.np.random.default_rng(1).integers(0, 256, blank.shape, dtype=self.np.uint8)
        empty = {"edges": [], "corners": [], "vanishingPoints": [], "rhythms": []}
        for frame in (blank, noise):
            measured = self.analyze(frame, rhythm=True)
            self.assertEqual(len(measured.pop("contrastGrid")["cells"]), 16)
            self.assertEqual(len(measured.pop("textureGrid")["cells"]), 16)
            self.assertEqual(measured, empty)
        for y in range(30, 231, 40):
            self.cv2.line(blank, (15, y), (380, y), (220, 220, 220), 3)
        parallel = self.analyze(blank)
        self.assertGreater(len(parallel["edges"]), 5)
        self.assertEqual(parallel["corners"], [])
        self.assertEqual(parallel["vanishingPoints"], [])
        self.assertEqual(self.analyze(blank, geometry=False, rhythm=False), empty)

    def test_low_corner_survives_crossing_clutter(self):
        """A corner has two joining arms, while unrelated through lines add no corner."""
        width, height = 400, 280
        frame = self.np.full((height, width, 3), 52, dtype=self.np.uint8)
        for first, second in (((78, 185), (130, 220)), ((130, 220), (220, 183)),
                              ((22, 32), (350, 70)), ((230, 20), (190, 140)),
                              ((25, 140), (320, 15))):
            self.cv2.line(frame, first, second, (220, 220, 220), 3, self.cv2.LINE_AA)
        result = self.analyze(frame)
        self.assertEqual(result["vanishingPoints"], [])
        self.assertEqual(len(result["corners"]), 1)
        corner = result["corners"][0]
        self.assertAlmostEqual(corner["x"] * width, 130, delta=4)
        self.assertAlmostEqual(corner["y"] * height, 220, delta=4)
        self.assertTrue(all(0 <= i < len(result["edges"]) for i in corner["edgeIndices"]))

    def test_edge_dedupe_keeps_neighboring_lines_and_disjoint_fragments(self):
        """Near-overlapping duplicate candidates collapse without bridging missing pixels."""
        from voice_studio.vision.frame_geometry import deduplicate_edges

        segments = self.np.array([[[0, 20], [100, 20]], [[2, 24], [101, 24]],
                                  [[0, 32], [98, 32]], [[120, 20], [180, 20]]], dtype=float)
        lengths = self.np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1)
        self.assertEqual(deduplicate_edges(segments, lengths, 6).tolist(), [0, 2, 3])

    def test_fence_guide_continues_only_across_a_supported_gap(self):
        """Keep a small occlusion in one boundary and stop at corners or surface changes."""
        from voice_studio.vision.frame_guides import guide_links

        frame = self.np.full((240, 400, 3), 63, self.np.uint8)
        frame[120:] = 140
        lines = self.np.array([[[30., 120], [155, 120]], [[173., 120], [340, 120]]])
        lengths = self.np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1)
        self.assertEqual(guide_links(frame, lines, lengths, [])[0][2:],
                         ([0, 1], "measured-across-gap", 1.0))
        self.assertEqual(guide_links(frame, lines, lengths, [(self.np.array([158, 120]), [], .8)]), [])
        frame[:, 160:169] = 218
        self.assertEqual(guide_links(frame, lines, lengths, []), [])

    def test_two_missing_bands_confirm_a_break_in_a_spatial_trend(self):
        """Allow one intervening gap and avoid reopening the line after a sustained break."""
        from voice_studio.vision.frame_trend import confirmed_prefix

        self.assertEqual(confirmed_prefix([True, False, True, False, False, True]), (3, 2))
        self.assertEqual(confirmed_prefix([True, True, False, True]), (4, 3))

    def test_paired_ruts_produce_a_road_axis_within_the_visible_road(self):
        """Validate a road trend from two supported tracks, not just a vanishing point."""
        frame = self.np.full((360, 640, 3), (47, 91, 62), self.np.uint8)
        frame[:90] = 112
        for start, end in (((312, 178), (149, 359)), ((337, 178), (475, 359))):
            self.cv2.line(frame, start, end, (131, 143, 141), 19)
        road = self.analyze(frame)["surfaces"][0]
        self.assertEqual((road["kind"], road["basis"]), ("road", "paired-ruts-trend"))
        near, far = road["axis"]
        self.assertGreater(near[1], .88)
        self.assertTrue(.47 <= far[1] <= .70)
        self.assertTrue(-105 <= road["angleDeg"] <= -70)

    def test_landscape_grid_does_not_draw_skyline_through_occlusion(self):
        """Report only measured stretches of the sky-to-ground boundary."""
        from unittest.mock import patch

        frame = self.np.full((360, 640, 3), (90, 114, 110), self.np.uint8)
        frame[:130] = (190, 171, 152)
        frame[:, 275:355] = (29, 40, 43)
        with patch.dict("os.environ", {"VOICE_SPATIAL_COLOR_GRID": "1"}):
            landscape = self.analyze(frame)["landscape"]
        self.assertEqual(landscape["basis"], "lab-grid-skyline")
        self.assertEqual(len(landscape["skyline"]), 2)
        for segment in landscape["skyline"]:
            self.assertTrue(all(abs(y - 130 / 360) < .04 for x, y in segment))
            self.assertTrue(all(not .44 < x < .55 for x, y in segment))
        with patch.dict("os.environ", {"VOICE_SPATIAL_COLOR_GRID": "off"}):
            self.assertNotIn("landscape", self.analyze(frame))

    def test_lane_paint_requires_visible_stripes_and_pavement(self):
        """Measure painted boundaries and reject the same strokes over clutter."""
        from voice_studio.vision.frame_lane_paint import painted_corridor

        frame = self.np.full((400, 720, 3), 89, self.np.uint8)
        self.cv2.line(frame, (328, 223), (143, 373), (25, 204, 229), 6)
        self.cv2.line(frame, (393, 223), (568, 373), (210, 210, 210), 6)
        road = painted_corridor(frame)
        self.assertIsNotNone(road)
        self.assertEqual(road[4], "paired-lane-paint")
        self.assertIsNone(painted_corridor(self.np.full_like(frame, 89)))
        frame[230:370, 280:410] = 21
        self.assertIsNone(painted_corridor(frame))

    def test_contrast_grid_distinguishes_clipping_from_local_detail(self):
        """Read immutable source exposure and detail on distinct regions of one frame."""
        frame = self.np.full((360, 640, 3), 130, self.np.uint8)
        frame[90:180, 160:320] = 250
        for x in range(340, 461, 12):
            self.cv2.line(frame, (x, 100), (x, 166), (66, 66, 66), 4)
        original = frame.copy()
        grid = self.analyze(frame)["contrastGrid"]
        self.assertEqual((grid["rows"], grid["columns"], len(grid["cells"])), (4, 4, 16))
        self.assertEqual(grid["bounds"], [0, 0, 1, 1])
        self.assertGreater(grid["cells"][5]["highlightClip"], .95)
        self.assertLess(grid["cells"][0]["detail"], .01)
        self.assertGreater(grid["cells"][6]["detail"], .05)
        self.np.testing.assert_array_equal(frame, original)
        self.assertNotIn("contrastGrid", self.analyze(frame, geometry=False, rhythm=True))

    def test_one_painted_boundary_is_kept_and_matched_to_the_previous_frame(self):
        """Separate measured and transferred edges without fabricating a road surface."""
        from voice_studio.vision.frame_lane_paint import painted_geometry
        from voice_studio.vision.road_boundary_tracking import carry_road_boundary

        frame = self.np.full((400, 720, 3), 89, self.np.uint8)
        self.cv2.line(frame, (328, 223), (143, 373), (25, 204, 229), 6)
        road, boundaries = painted_geometry(frame)
        self.assertIsNone(road)
        self.assertEqual([(row["side"], row["basis"]) for row in boundaries],
                         [("left", "measured-lane-paint")])
        self.cv2.line(frame, (393, 223), (568, 373), (210, 210, 210), 6)
        paired, previous_boundaries = painted_geometry(frame)
        self.assertIsNotNone(paired)
        for row in [*boundaries, *previous_boundaries]:
            row["points"] = (row["points"] / [720, 400]).tolist()
        prior = {"roadBoundaries": previous_boundaries}
        current = {"roadBoundaries": boundaries}
        motion = {"status": "ok", "confidence": .95, "scale": 1., "rollDeg": 0., "shiftX": 0., "shiftY": 0.}
        carry_road_boundary(prior, current, motion, 250, 720 / 400)
        self.assertEqual(current["roadBoundaries"][1]["basis"], "same-shot-lane-transfer")
        self.assertEqual(current["roadBoundaries"][1]["fromMs"], 250)
        next_frame = {"roadBoundaries": boundaries}
        carry_road_boundary(current, next_frame, motion, 700, 720 / 400)
        self.assertEqual(next_frame["roadBoundaries"], boundaries)

    def test_text_on_either_side_panel_is_not_a_window(self):
        """Keep frame edges while removing the pane hypothesis on a text-heavy UI."""
        frame = self.np.full((360, 640, 3), 40, self.np.uint8)
        frame[:, 420:605] = 245
        self.cv2.line(frame, (420, 120), (605, 120), (40, 40, 40), 4)
        for mirrored in (False, True):
            panel = frame.copy()
            if mirrored:
                panel = self.cv2.flip(panel, 1)
            self.assertIn("window", [item["kind"] for item in self.analyze(panel).get("surfaces", [])])
            for y in range(90, 320, 35):
                self.cv2.putText(panel, "HELLO 123", (44 if mirrored else 429, y),
                                 self.cv2.FONT_HERSHEY_SIMPLEX, .8, (10, 10, 10), 2)
            facts = self.analyze(panel)
            self.assertTrue(facts["edges"])
            self.assertNotIn("window", [item["kind"] for item in facts.get("surfaces", [])])

    def test_face_occupancy_is_local_to_the_pane_in_letterboxed_video(self):
        """A face elsewhere must not cancel a real window on the other side."""
        frame = self.np.zeros((480, 640, 3), self.np.uint8)
        frame[90:390] = 45
        frame[115:240, 420:605] = 195
        self.cv2.line(frame, (420, 162), (605, 162), (40, 40, 40), 4)
        for left, expected in ((.1, True), (.65, False), (.71, True)):
            facts = self.analyze(frame, faces=[[left, .22, .29, .24]])
            self.assertEqual(any(item["kind"] == "window" for item in facts.get("surfaces", [])), expected)

    def test_road_allows_shadows_but_rejects_two_different_materials(self):
        """Two plausible shoulders can frame unrelated parts of the foreground."""
        from voice_studio.vision.frame_road import consistent_road_material, shoulder_contrast

        lab = self.np.full((160, 260, 3), (100, 100, 140), self.np.uint8)
        polygon = self.np.array([[90, 70], [160, 70], [210, 155], [40, 155]])
        self.cv2.fillConvexPoly(lab, polygon, (130, 128, 128))
        right = lab[:, 125:]
        inside = right[:, :, 0] == 130
        right[inside] = (215, 128, 128)
        self.assertTrue(consistent_road_material(lab, polygon))
        right[inside] = (215, 150, 128)
        self.assertGreater(shoulder_contrast(lab, polygon), 0)
        self.assertFalse(consistent_road_material(lab, polygon))

    def test_room_recognizes_window_wall_and_one_closed_tabletop(self):
        """Require several kinds of corroboration on independent indoor structures."""
        frame = self.np.full((360, 640, 3), (63, 92, 134), self.np.uint8)
        frame[242:] = (37, 43, 45)
        self.cv2.rectangle(frame, (410, 46), (575, 211), (190, 163, 120), -1)
        self.cv2.rectangle(frame, (410, 46), (575, 211), (24, 24, 24), 4)
        self.cv2.line(frame, (410, 117), (575, 117), (24, 24, 24), 4)
        top = self.np.array([(170, 301), (296, 267), (470, 304), (300, 344)])
        self.cv2.fillConvexPoly(frame, top, (120, 110, 95))
        result = self.analyze(frame)
        by_kind = {row["kind"]: row for row in result["surfaces"]}
        self.assertEqual(set(by_kind), {"table", "wall", "window"})
        self.assertEqual(len(result["surfaces"]), 3)
        self.assertEqual(by_kind["table"]["basis"], "closed-tabletop-edges")
        self.assertTrue(all(index < len(result["edges"]) for row in by_kind.values() for index in row["edgeIndices"]))
        json.dumps(result, allow_nan=False)
