"""Check signal recovery, cache identity and same-shot acceptance."""

from importlib.util import find_spec
from unittest import TestCase, skipUnless

from voice_studio.mod_runtime import current_snapshot, execution_scope, layer_fingerprint, registry
from voice_studio.vision.video_scene import scene_pilot_features


class TrafficSignalSettingsTests(TestCase):
    def test_pilot_can_run_without_frame_changes_and_invalidates_scene_cache(self):
        """Freeze the flag in a worker snapshot without changing stored Studio settings."""
        wire = current_snapshot().to_wire()
        mod = wire["mods"]["builtin.frame-changes"]
        mod["enabled"] = False
        mod["settings"]["trafficSignalRecovery"] = False
        with execution_scope(registry().snapshot_from_wire(wire)):
            self.assertNotIn("trafficSignalRecovery", scene_pilot_features())
            before = layer_fingerprint("scene"), layer_fingerprint("speech")
        mod["settings"]["trafficSignalRecovery"] = True
        with execution_scope(registry().snapshot_from_wire(wire)):
            self.assertTrue(scene_pilot_features()["trafficSignalRecovery"])
            self.assertNotEqual(layer_fingerprint("scene"), before[0])
            self.assertEqual(layer_fingerprint("speech"), before[1])


@skipUnless(find_spec("cv2") and find_spec("numpy"), "optional Studio vision runtime")
class TrafficSignalPassTests(TestCase):
    def test_weak_box_needs_second_measurement_without_crossing_a_cut(self):
        """Retain an ordinary detection and attach weak measures only inside the same shot."""
        from types import SimpleNamespace
        from unittest.mock import patch
        from voice_studio.vision.traffic_signal_pass import TrafficSignalPass

        frames = [{"shot": shot, "timeMs": stamp, "objects": []}
                  for shot, stamp in [(0, 0), (0, 900), (0, 1000), (1, 1600)]]
        frames[0]["objects"].append({"label": "car", "score": .8, "box": [.1, .4, .4, .3]})
        lamp = {"label": "traffic light", "score": .42, "box": [.6, .2, .03, .06]}
        pilot = TrafficSignalPass()
        detector = SimpleNamespace(model_runs=0)
        with patch("voice_studio.vision.traffic_signal_pass.local_proposals", return_value=([lamp], 1)):
            for frame in frames:
                pilot.observe(detector, None, frame)
        self.assertEqual(pilot.finish()["added"], 2)
        self.assertEqual([len(row["objects"]) for row in frames], [2, 1, 0, 0])
        self.assertEqual(frames[0]["objects"][0]["label"], "car")

    def test_vehicle_seed_is_rejected_and_model_calls_are_bounded(self):
        """Reject a lamp within a vehicle body and cap inference on numerous red spots."""
        from unittest.mock import Mock
        import cv2
        import numpy as np
        from voice_studio.vision.traffic_signal_pass import local_proposals, signal_seeds

        frame = np.zeros((300, 480, 3), dtype=np.uint8)
        for x in [48, 112, 176, 240, 304, 368]:
            cv2.circle(frame, (x, 124), 4, (0, 0, 255), -1)
        objects = [{"label": "car", "score": .8, "box": [.07, .28, .10, .24]}]
        self.assertEqual(len(signal_seeds(frame, objects)), 5)
        detector = Mock()
        detector.detect_region.return_value = []
        self.assertEqual(local_proposals(detector, frame, objects), ([], 3))
        self.assertEqual(detector.detect_region.call_count, 3)

    def test_screen_markers_and_weak_amber_are_excluded_without_hiding_red(self):
        """Keep weak red candidates, reject warm lamp impostors and respect a measured screen."""
        from unittest.mock import Mock
        import cv2
        import numpy as np
        from voice_studio.vision.traffic_signal_pass import local_proposals

        frame = np.zeros((300, 480, 3), dtype=np.uint8)
        cv2.circle(frame, (120, 120), 5, (0, 0, 255), -1)
        cv2.circle(frame, (360, 120), 5, (0, 140, 255), -1)
        weak_red = {"label": "traffic light", "box": [.23, .38, .04, .06], "score": .42}
        amber = {"label": "traffic light", "box": [.73, .38, .04, .06], "score": .42}
        detector = Mock()
        detector.detect_region.return_value = [weak_red, amber]
        self.assertEqual(local_proposals(detector, frame, []), ([weak_red], 2))

        stronger = {**amber, "score": .48}
        detector.detect_region.return_value = [weak_red, stronger]
        screen = {"label": "cell phone", "box": [.2, .32, .13, .2], "score": .7}
        self.assertEqual(local_proposals(detector, frame, [screen]), ([stronger], 1))
