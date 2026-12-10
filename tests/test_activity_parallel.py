"""Check ordered detector output and the borrowed-input lifetime across frontends."""

from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from threading import Event
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch


@skipUnless(find_spec("cv2") and find_spec("numpy"), "Requires the vision runtime")
class ActivityParallelTests(TestCase):
    def test_rolling_detectors_keep_a_bounded_source_clock(self):
        from voice_studio.workers.light_asd_worker import parallel_detections

        next_frame_started = Event()
        produced = consumed = 0

        def source():
            nonlocal produced
            for number in range(11):
                produced += 1
                self.assertLessEqual(produced - consumed, 4)
                yield SimpleNamespace(number=number, color=number)

        def detect(number):
            if number == 1:
                next_frame_started.set()
            if number == 0:
                self.assertTrue(next_frame_started.wait(1))
            return 1, number * 2

        for sample, detection, measured in parallel_detections(source(), lambda: SimpleNamespace(detect=detect)):
            self.assertEqual(sample.number, consumed)
            self.assertEqual(detection, 2 * consumed)
            self.assertTrue(measured)
            consumed += 1
        self.assertEqual(produced, 11)
        self.assertEqual(consumed, produced)

    def test_parallel_frontends_finish_borrowed_reads_on_visual_failure(self):
        from voice_studio.workers import light_asd_worker

        audio_finished = Event()
        visual_finished = Event()

        def audio(*_):
            self.assertTrue(visual_finished.wait(1))
            audio_finished.set()
            return 1

        def visual(_):
            visual_finished.set()
            raise ValueError("visual failure")

        with ThreadPoolExecutor(max_workers=1) as worker:
            with patch.object(light_asd_worker, "acoustic_features", audio):
                with self.assertRaisesRegex(ValueError, "visual failure"):
                    light_asd_worker.audiovisual_embeddings(SimpleNamespace(forward_visual_frontend=visual),
                                                          object(), object(), worker)
                self.assertTrue(audio_finished.is_set())
