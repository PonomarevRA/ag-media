"""Regression checks for exact scene work elimination on the pilot path."""
import os
from pathlib import Path
from time import perf_counter
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None

if cv2 is not None:
    from voice_studio.vision import frame_batch, frame_pool, scene_objects, scene_ocr, scene_ocr_reuse, video_scene
    from voice_studio.vision.scene import adaptive


def sample(index, **fields):
    """Build a source-clock observation with independent detector and OCR controls."""
    row = dict(shot=0, timeMs=index * 40, sourceFrame=index, objects=True, sectors=False,
               anchor=False, phase=None, faces=[], ocr=True)
    row.update(fields)
    return row


@unittest.skipIf(cv2 is None, "Requires the local vision runtime")
class SceneReuse(unittest.TestCase):
    """Keep a short-lived change, timing and retry behavior when frames repeat."""

    def setUp(self):
        """Use a separate shot directory and enable exactly the pilot features under test."""
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict("os.environ", AG_MEDIA_PILOT="1", AG_MEDIA_OCR_REUSE="1",
                                     AG_MEDIA_SCENE_REUSE="1", AG_MEDIA_ADAPTIVE_FRAMES="exact",
                                     VOICE_RECOGNITION_PHOTOMETRY="auto"))

    def test_primary_decode(self):
        """Drop only requests with no eligible region. Retain a single 40 ms flash."""
        samples = [sample(i) for i in range(10)]
        samples[0]["phase"] = "early"
        samples[1]["phase"] = "late"  # inside the 350 ms cooldown
        samples[2]["peak"] = True
        samples[9]["phase"] = "middle"
        for i in range(10):
            image = np.full((64, 96, 3), i * 20, np.uint8)
            self.assertTrue(cv2.imwrite(str(self.folder / f"{i:04}.jpg"), image))
        outputs, reads = [], []
        for enabled in ("0", "1"):
            with (patch.dict("os.environ", AG_MEDIA_SCENE_REUSE=enabled),
                  patch.object(frame_pool, "read_frame", wraps=frame_pool.read_frame) as reader,
                  patch.object(video_scene, "recognize_primary_ocr", side_effect=lambda jobs, _: jobs)):
                outputs.append(video_scene.prepare_primary_ocr(self.folder, samples, cv2))
                reads.append(reader.call_count)
        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual([job[0] for job in outputs[1]], [0, 80, 360, 360])
        self.assertEqual(reads, [10, 3])

    def test_region_clock(self):
        """Preserve inclusive cooldown boundaries and each region's filename index."""
        row = sample(0, anchor=True, faces=[[0, 0, .2, .2]])
        history = {(0, scene_ocr.BOTTOM): (0, None), (0, scene_ocr.FULL): (1500, None)}
        row["timeMs"] = 1699
        self.assertEqual(video_scene.pending_ocr_regions(row, history), [])
        row["timeMs"] = 1700
        self.assertEqual(video_scene.pending_ocr_regions(row, history), [(1, scene_ocr.BOTTOM, None)])
        row["timeMs"] = 1850
        self.assertEqual(len(video_scene.pending_ocr_regions(row, history)), 2)

    def test_prefetch_keeps_clock(self):
        """Only byte matches defer speculative work. Same size and a new shot are misses."""
        rows = [sample(i) for i in range(6)]
        rows[1]["peak"] = True
        rows[4]["shot"] = rows[5]["shot"] = 1
        for i, encoded in enumerate([b"ABC", b"ABD", b"ABC", b"ABC", b"ABC"]):
            (self.folder / f"{i:04}.jpg").write_bytes(encoded)
        self.assertEqual(adaptive._exact_repeats(self.folder, rows), {2: "repeat", 3: "repeat"})
        detector = Mock(reuse_views=True)
        with (patch.object(frame_batch, "batch_width", return_value=1),
              patch.object(adaptive, "is_replacement", return_value=False)):
            results = list(adaptive.scene_samples(self.folder, dict(samples=rows), detector, set(), False))
        self.assertEqual([r[1] for r in results], rows)
        self.assertTrue(all(r[1]["objects"] for r in results))

    def test_exact_model_input(self):
        """Do not mix thresholds, shots, mutable output boxes or one-pixel changes."""
        detector = scene_objects.ObjectDetector.__new__(scene_objects.ObjectDetector)
        detector.enable_primary_history()
        detector.prepared = []
        detector.cache_hits = 0
        detector.detect_resized_view = Mock(side_effect=lambda *args, **kw: [dict(box=[1])])
        image = np.zeros((24, 32, 3), np.uint8)
        changed = image.copy()
        changed[19, 12, 1] = 1
        detector.primary_objects(image, False, {})[0]["box"][0] = 5
        detector.primary_objects(changed, False, {})
        self.assertEqual(detector.primary_objects(image.copy(), False, {})[0]["box"], [1])
        detector.primary_objects(image, False, {"minimum_score": .9})
        detector.primary_objects(image, True, {})
        detector.clear_view_cache()
        detector.primary_objects(image, False, {})
        self.assertEqual(detector.detect_resized_view.call_count, 5)
        self.assertEqual(detector.cache_hits, 1)

    @unittest.skipUnless(os.getenv("AG_MEDIA_V7_REAL") == "1", "Opt-in local NanoDet test")
    def test_real_repeats(self):
        """Compare full model invocations for a repeated screen and a 40 ms flash."""
        from voice_paths import model_path

        weights = model_path("vision", "nanodet.onnx")
        self.assertTrue(weights.is_file(), "Install the pilot's standard NanoDet weights")
        self.enterContext(patch.dict("os.environ", AG_MEDIA_GRAPH="off", AG_MEDIA_NANODET_BATCH="1",
                                     VOICE_RECOGNITION_PHOTOMETRY="off"))
        self.addCleanup(cv2.setNumThreads, cv2.getNumThreads())
        cv2.setNumThreads(0)
        rows = []
        for i, letter in enumerate("ABABACABABAB"):
            image = np.zeros((360, 640, 3), np.uint8)
            cv2.putText(image, letter, (90, 130), cv2.FONT_HERSHEY_DUPLEX, 2, (255, 255, 255), 4)
            self.assertTrue(cv2.imwrite(str(self.folder / f"{i:04}.jpg"), image))
            rows.append(sample(i, peak=letter == "C"))
        request = dict(samples=rows, objectSampling="basic")
        for width in (1, 2):
            observed = []
            for enabled in ("0", "1"):
                detector = scene_objects.ObjectDetector(weights, reuse_views=True)
                timeline = []
                start = perf_counter()
                with (patch.dict("os.environ", AG_MEDIA_SCENE_REUSE=enabled),
                      patch.object(frame_batch, "batch_width", return_value=width)):
                    stream = adaptive.scene_samples(self.folder, request, detector, set(), False)
                    for _, row, _, image, _ in stream:
                        self.assertTrue(row["objects"])
                        timeline.append((row["timeMs"], detector.detect(image, sectors=False)))
                elapsed = round((perf_counter() - start) * 1000)
                print(f"NanoDet workers={width} reuse={enabled} runs={detector.model_runs} ms={elapsed}")
                self.assertEqual(detector.model_runs, 3 if enabled == "1" else 12)
                self.assertEqual([t for t, _ in timeline], [row["timeMs"] for row in rows])
                observed.append(timeline)
            self.assertEqual(observed[0], observed[1])

    def test_retry_replays_only_complete_results(self):
        """Never retain degraded OCR output, or merge different option tuples."""
        path = self.folder / "a.png"
        path.write_bytes(b"same")
        jobs = [(40, path, scene_ocr.FULL, 20, 20)]
        read = Mock(side_effect=[([[]], {"ocr": status}) for status in ("partial", "ok", "ok")])
        with scene_ocr_reuse.scene_ocr_run(None, 0) as scope:
            retry = scope.corrected
            for option in ("first", "first", "first", "second"):
                retry.read_native(jobs, read, option)
            self.assertEqual(read.call_count, 3)
            self.assertEqual(retry.reused, 1)

    def test_corrected_ocr(self):
        """Equal corrected crops count twice in the quota but invoke the backend once."""
        path = self.folder / "corrected.png"
        path.write_bytes(b"same")
        jobs = [(40, path, scene_ocr.FULL, 20, 20), (80, path, (.1, .2, .5, .5), 20, 20)]
        dispatches = []

        def engine(selected, **options):
            """Simulate native empty reads and a successful corrected retry."""
            retry = options.get("adaptive_retry", False)
            dispatches.append((retry, len(selected)))
            lines = [dict(text="word", score=.9, box=[.2, .2, .4, .2])] if retry else []
            return [lines for _ in selected], {"ocr": "ok"}

        with (scene_ocr_reuse.scene_ocr_run(None, 0) as scope,
              patch.object(scene_ocr, "read_batches", side_effect=engine),
              patch("voice_studio.vision.recognition_ocr_retry.prepared_ocr_job",
                    side_effect=lambda job, *args: job)):
            readings, _ = scene_ocr.recognize(jobs)
        self.assertEqual(dispatches, [(False, 1), (True, 1)])
        self.assertEqual(scope.adaptive_crops, 2)
        self.assertEqual(scope.corrected.reused, 1)
        self.assertEqual(set(readings), {40, 80})
        self.assertNotEqual(readings[40][0]["box"], readings[80][0]["box"])
