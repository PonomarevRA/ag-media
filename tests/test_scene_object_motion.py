"""Exercise ground direction using measured boundaries, clocks and camera compensation."""

from unittest import TestCase

from voice_studio.vision.scene_object_motion import measure_sample, track_positions, vertical_reference


class SceneObjectMotionTests(TestCase):
    def setUp(self):
        self.geometry = {
            "timeMs": 450,
            "cameraMotion": {"status": "ok", "confidence": .95, "startMs": 0, "endMs": 450,
                             "rollDeg": 0, "scale": 1, "shiftX": .05, "shiftY": 0},
            "edges": [{"x1": .40, "y1": .40, "x2": .18, "y2": .90},
                      {"x1": .60, "y1": .40, "x2": .82, "y2": .90}],
        }
        self.original = [0, [.40, .64, .10, .23], .94]

    def measurements(self, ending, cuts=()):
        """Give the same identified road user two detector-backed positions."""
        history = {"objectTimeline": [{"label": "car", "id": "car-1", "boxSamples": [
            self.original, [450, ending, .94],
        ]}]}
        return measure_sample(self.geometry, track_positions(history), cuts, 16 / 9)

    def test_motion_uses_both_visible_boundaries_and_the_camera_transform(self):
        """The moving contact approaches a known vanishing point after registration."""
        motion, = self.measurements([.45, .555, .10, .23])
        self.assertEqual(motion["direction"], "toward-convergence")
        self.assertEqual(motion["edgeIndices"], [0, 1])
        self.assertAlmostEqual(motion["convergence"][0], .5)
        self.assertAlmostEqual(motion["convergence"][1], .173, delta=.005)
        self.assertAlmostEqual(motion["from"][0], motion["to"][0])

    def test_guard_against_camera_only_motion_and_cross_cut_tracks(self):
        """Changing camera position alone cannot create an object movement arrow."""
        self.assertEqual(self.measurements([.45, .64, .10, .23]), [])
        self.assertEqual(self.measurements([.45, .555, .10, .23], [225]), [])
        self.geometry["cameraMotion"]["status"] = "insufficient"
        self.assertEqual(self.measurements([.45, .555, .10, .23]), [])

    def test_measured_road_plane_suppresses_global_parallax_for_ground_contact(self):
        """Select the local registration for matched timestamps and inside-road contacts."""
        self.geometry["surfaces"] = [{
            "kind": "road", "polygon": [[.2, .6], [.8, .6], [.9, .95], [.1, .95]],
            "localTransform": [[1, 0, .09], [0, 1, 0], [0, 0, 1]],
            "confirmation": {"fromMs": 0},
        }]
        self.assertEqual(self.measurements([.49, .64, .10, .23]), [])
        motion, = self.measurements([.49, .57, .10, .23])
        self.assertEqual(motion["basis"], "same-shot-road-plane")
        self.geometry["surfaces"][0]["confirmation"]["fromMs"] = 80
        motion, = self.measurements([.49, .64, .10, .23])
        self.assertEqual(motion["basis"], "background-features")

    def test_parallel_structural_edges_can_explain_sideways_motion(self):
        geometry = {"edges": [{"x1": .70, "y1": .25, "x2": .70, "y2": .87},
                              {"x1": .79, "y1": .35, "x2": .78, "y2": .61}]}
        self.assertEqual(vertical_reference(geometry, (.48, .75), (-.04, .001), 16 / 9), [0, 1])
        self.assertIsNone(vertical_reference(geometry, (.48, .75), (-.04, .1), 16 / 9))
