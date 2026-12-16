"""Check bounded prefix lookahead independently of Metal device availability."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
else:
    from voice_studio.vision import temporal_nano as temporal
    from voice_studio.vision.scene import adaptive


def row(ms, shot=0, **flags):
    """Return an ordinary detector input with optional protected evidence."""
    return dict(timeMs=ms, shot=shot, objects=True, sectors=False, **flags)


@skipUnless(cv2 is not None, "Requires the vision runtime")
class QueueTests(TestCase):
    """Use the production batch loader with deterministic model substitutes."""

    def setUp(self):
        """Use isolated detector instances and a local set of tiny JPEGs."""
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        for index in range(9):
            pixels = np.full((64, 80, 3), 70 + index, np.uint8)
            self.assertTrue(cv2.imwrite(str(self.path / f"{index:04}.jpg"), pixels))
        self.detector = Mock(prepared=[], model_runs=0, graph=None)
        lane = self.detector.fork.return_value
        lane.prepared = []
        lane.model_runs = 0
        lane.graph = None
        lane.fork.return_value.prepare_views.return_value = [("protected", .3, [])]
        self.detector.decode_view.return_value = self.detector.detect_resized_view.return_value = []
        self.encoder = Mock(last_mode="full")
        self.encoder.stats.return_value = {}
        self.encoder.encode.side_effect = lambda data: data[:, :, 200, 200].copy()
        self.route = temporal.TemporalRoute("metal", self.encoder, None, False)

    def frames(self, rows, width=2):
        """Preserve the actual observation order, including regular batched work."""
        with patch.object(temporal, "open_route", return_value=self.route), \
                patch.dict(os.environ, AG_MEDIA_TEMPORAL="metal", AG_MEDIA_NANODET_BATCH="1"), \
                patch.object(adaptive.frame_batch, "batch_width", return_value=width):
            yield from adaptive._selected_frames(self.path, {"samples": rows}, self.detector,
                                                  set(), False, False, True)

    def test_overlap_and_retry_ownership(self):
        """Block the first tail until the next prefix has already replaced its scratch."""
        second = Event()
        snapshots = []

        def encode(data):
            """Expose a change of mode and input data during the first decode."""
            snapshots.append(data.copy())
            if len(snapshots) == 2:
                self.encoder.last_mode = "partial"
                second.set()
            return data[:, :, 200, 200].copy()

        def heads(features):
            """Timeout protects against a regression to synchronous scheduling."""
            if not second.wait(3):
                return None
            return [features]

        self.encoder.encode.side_effect = encode
        self.encoder.heads.side_effect = heads
        observed = []
        self.detector.decode_view.side_effect = lambda *args, graph_input: observed.append(graph_input.copy()) or []
        rows = [row(0), row(25), row(50)]
        stream = self.frames(rows)
        self.assertEqual(next(stream)[0], 0)
        self.assertTrue(second.is_set())
        self.assertEqual(len(snapshots), 2)
        self.assertEqual([entry[0] for entry in stream], [1, 2])
        self.assertFalse(self.route.disabled)
        self.assertEqual(self.route.counts["full"], 1)
        self.assertEqual(self.route.counts["partial"], 2)
        for expected, actual in zip(snapshots, observed, strict=True):
            np.testing.assert_array_equal(actual, expected)

    def test_boundaries_and_ordinary_prefetch(self):
        """An exact repeat cannot carry stale logits through gaps, protected rows or cuts."""
        self.encoder.encode.side_effect = None
        self.encoder.encode.return_value = np.ones(1)
        rows = [row(0), row(350), row(550), row(600, peak=True), row(650), row(660, 1),
                row(1250, 1), row(1230, 1), row(1290, 1, peak=True)]
        observed = []
        for index, original, *_ in self.frames(rows):
            observed.append(original)
            if rows[index].get("peak"):
                self.assertEqual(self.detector.prepared, [("protected", .3, [])])
        self.assertEqual(observed, rows)
        self.assertEqual(self.route.counts["exact_exit"], 1)
        self.assertEqual(self.encoder.reset.call_count, 5)
        self.assertEqual(self.detector.prepared, [])

    def test_supplemental_gap(self):
        """Rows skipped by the batch reader still end feature and detection history."""
        self.encoder.encode.side_effect = None
        self.encoder.encode.return_value = np.ones(1)
        rows = [row(0), row(1, supplementalOnly=True), row(2)]
        self.assertEqual([entry[0] for entry in self.frames(rows)], [0, 2])
        self.assertEqual(self.encoder.reset.call_count, 2)
        self.assertEqual(self.route.counts["tails"], 2)
        self.assertGreater(self.route.counts["queue_wait_ns"], 0)

    def test_rejection_and_provider_failure(self):
        """Neither pending work nor old detections may survive a failed verification."""
        for failed in (False, True):
            self.route = temporal.TemporalRoute("metal", self.encoder, None, False)
            if failed:
                self.encoder.encode.side_effect = RuntimeError("GPU")
            self.detector.decode_view.return_value = ["wrong"]
            observed = []
            for index, *_ in self.frames([row(0), row(25), row(50)]):
                observed.append(index)
                if failed or index:
                    self.assertEqual(self.detector.prepared, [])
                else:
                    self.assertEqual(self.detector.prepared[0][2], [])
            self.assertEqual(observed, [0, 1, 2])
            self.assertTrue(self.route.disabled)
        self.assertEqual(self.detector.clear_view_cache.call_count, 2)

    def test_equal_maps_drain_queued_failure(self):
        """Distinct inputs with identical features cannot silently discard an ORT failure."""
        self.encoder.encode.side_effect = None
        self.encoder.encode.return_value = np.ones(1)
        self.encoder.heads.side_effect = [["ok"], RuntimeError("failed tail"), ["next"]]
        rows = list(self.frames([row(0), row(10), row(20)]))
        self.assertEqual(len(rows), 3)
        self.assertTrue(self.route.disabled)
        self.assertEqual(self.route.counts["errors"], 1)

    def test_parallel_tails_keep_order(self):
        """Hold the first CPU tail until a second one has started on the wider queue."""
        first = Event()
        second = Event()
        seen = []

        def heads(features):
            """Fail the test if two heads executions cannot overlap."""
            if first.is_set():
                second.set()
            else:
                first.set()
                if not second.wait(3):
                    raise RuntimeError("no CPU overlap")
            return features.copy()

        def decode(result, view, *args, graph_input):
            """Check the input slot still belongs to the matching queued features."""
            seen.append(np.array_equal(result, graph_input[:, :, 200, 200]))
            return []

        self.encoder.heads.side_effect = heads
        self.detector.decode_view.side_effect = decode
        rows = list(self.frames([row(10 * i) for i in range(9)], width=4))
        self.assertFalse(self.route.disabled)
        self.assertTrue(second.is_set())
        self.assertEqual([r[0] for r in rows], list(range(9)))
        self.assertEqual(seen, [True] * 9)

    def test_close_joins_producer(self):
        """Closing a consumer releases staged views without advancing beyond its successor."""
        stream = self.frames([row(10), row(20), row(30)])
        next(stream)
        stream.close()
        self.assertEqual(self.detector.prepared, [])
        self.assertLessEqual(self.encoder.encode.call_count, 2)

    def test_replacement_keeps_original_route(self):
        """A custom detector must never load the built-in Metal graph or fork a GPU lane."""
        with patch.dict(os.environ, AG_MEDIA_PILOT="1", AG_MEDIA_TEMPORAL="metal",
                        AG_MEDIA_ADAPTIVE_FRAMES="exact"), \
                patch.object(adaptive, "is_replacement", return_value=True), \
                patch.object(adaptive.frame_batch, "batch_width", return_value=1), \
                patch.object(temporal, "open_route") as opened:
            rows = list(adaptive.scene_samples(self.path, {"samples": [row(0)]}, self.detector, set(), False))
        self.assertEqual(len(rows), 1)
        opened.assert_not_called()
        self.detector.fork.assert_not_called()

    def test_device_policy(self):
        """CPU-only and low-memory launches bypass the optional GPU implementation."""
        from voice_studio.model_manager import MANAGER
        with patch.dict(os.environ, AG_MEDIA_TEMPORAL="metal", AG_MEDIA_PILOT="1"), \
                patch.object(MANAGER, "plan", return_value=Mock(gpu=False)) as plan:
            with patch.dict(os.environ, AG_MEDIA_PILOT_DEVICE="cpu"):
                self.assertIsNone(temporal.open_route(self.detector, False))
                plan.assert_not_called()
            with patch.dict(os.environ, AG_MEDIA_PILOT_DEVICE="auto"):
                self.assertIsNone(temporal.open_route(self.detector, False))
                plan.assert_called_once()

    @skipUnless(os.getenv("AG_MEDIA_V9_REAL") == "1", "Requires local NanoDet and Metal")
    def test_real_mixed_stream(self):
        """Compare every output against OpenCV across edited and protected observations."""
        from voice_paths import model_path
        from voice_studio.vision.scene_objects import ObjectDetector

        weights = model_path("vision", "nanodet.onnx")
        rows = []
        for index in range(12):
            pixels = np.zeros((360, 640, 3), np.uint8)
            cv2.putText(pixels, str(index), (110, 130), cv2.FONT_HERSHEY_DUPLEX, 2, (255, 255, 255), 4)
            self.assertTrue(cv2.imwrite(str(self.path / f"{index:04}.jpg"), pixels))
            rows.append(row(index * 40, peak=index in (3, 9)))

        request = dict(samples=rows, objectSampling="basic")
        timelines = []
        with patch.dict(os.environ, AG_MEDIA_PILOT="1", AG_MEDIA_GRAPH="off",
                        AG_MEDIA_NANODET_BATCH="1", AG_MEDIA_PILOT_DEVICE="auto",
                        AG_MEDIA_SCENE_REUSE="1", AG_MEDIA_ADAPTIVE_FRAMES="exact"), \
                patch.object(adaptive.frame_batch, "batch_width", return_value=2), \
                patch.object(temporal.inference_pilot, "event") as event:
            for mode in ("off", "metal"):
                detector = ObjectDetector(weights, reuse_views=True)
                timeline = []
                with patch.dict(os.environ, AG_MEDIA_TEMPORAL=mode):
                    for index, _, _, image, _ in adaptive.scene_samples(self.path, request, detector, set(), False):
                        timeline.append((index, detector.detect(image, sectors=False)))
                timelines.append(timeline)
        self.assertEqual(timelines[0], timelines[1])
        reports = [call.kwargs for call in event.call_args_list if call.args == ("temporal_nano",)]
        self.assertEqual(len(reports), 1, event.call_args_list)
        self.assertFalse(reports[0]["disabled"])
        self.assertEqual(reports[0]["inputs"], 10)
        self.assertGreater(reports[0]["queue_wait_ns"], 0)
        self.assertGreater(reports[0]["gpu_submissions"], 0)
