"""Small deterministic tests for scheduling, cancellation and streaming order."""
from contextlib import ExitStack
import os
from pathlib import Path
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from voice_studio.core.analysis_cancel import AnalysisCancelled, analysis_cancellation, check_cancelled
from voice_studio.graph.media_stage_selection import StageSelection
from voice_studio.speech import media_transcript as pipeline
from voice_studio.vision import video_scene as scene


class VideoPipeline(unittest.TestCase):
    """Exercise scheduling via rendezvous between worker and caller, without loading model weights."""

    def setUp(self):
        """Freeze only the scheduling inputs that differ across development hosts."""
        self.enterContext(patch.dict(os.environ, AG_MEDIA_PILOT="1", VOICE_VIDEO_PARALLEL="1"))
        os.environ.pop("VOICE_SCENE_SCAN_DELAY", None)
        self.enterContext(patch.object(pipeline, "host_threads", return_value=8))
        self.enterContext(patch.object(pipeline, "host_memory_mib", return_value=8192))
        self.enterContext(patch.object(pipeline, "pilot_resources", return_value=None))
        self.replacement = self.enterContext(patch.object(pipeline, "is_replacement", return_value=False))
        self.cache = SimpleNamespace(selection=StageSelection(), manifest={"layers": {}})

    def test_decline_scene_overlap(self):
        """Do not launch a new worker on low budget, cache hit, skipped or replaced stages."""
        with ExitStack() as stack, patch.object(pipeline, "prepare_scene_during_faces") as start:
            def plan(overlap=True):
                """Resolve the scene strategy before any mocked speech stage."""
                return pipeline.schedule_scene_scan(self.cache, stack, Path("clip"), True, overlap)

            self.assertEqual(plan(False)[0], 0)
            self.replacement.return_value = True
            self.assertEqual(plan()[0], 0)
            self.replacement.return_value = False
            self.cache.selection = StageSelection(["speech"])
            self.assertEqual(plan()[0], 0)
            self.cache.selection = StageSelection()
            self.cache.manifest["layers"]["scene"] = {}
            self.assertEqual(plan()[0], 0)
            self.cache.selection = StageSelection(forced=["scene"])
            os.environ["VOICE_SCENE_SCAN_DELAY"] = "0"
            self.assertEqual(plan()[0], 0)
            os.environ["VOICE_SCENE_SCAN_DELAY"] = "8"
            self.assertEqual(plan()[0], 8)
            start.assert_not_called()

    def test_start_once_before_faces(self):
        """The same prepared result is available later, with no second timer or decode."""
        entered = Event()
        sample = ([(0, 0)], set(), {})

        def scan(*args, **kwargs):
            """Register that the scan runs before the caller asks for its result."""
            entered.set()
            return sample

        with patch.object(scene, "scan_scene", side_effect=scan) as decoder, ExitStack() as stack:
            delay, prepared = pipeline.schedule_scene_scan(self.cache, stack, Path("clip"), True, True)
            self.assertEqual(delay, 0)
            self.assertTrue(entered.wait(2))
            self.assertIs(prepared()[0], sample)
            self.assertIs(prepared()[0], sample)
            decoder.assert_called_once()

    def test_scene_failure_allows_normal_decode(self):
        """A recoverable speculative error hands the decision back to review_scene."""
        with patch.object(scene, "scan_scene", side_effect=ValueError("test")), self.assertLogs(scene.__name__):
            with scene.prepare_scene_during_faces(Path("clip"), "mov", 0) as (_, prepared):
                self.assertIsNone(prepared())

    def test_cancel_scene(self):
        """An upload cancellation propagates through the worker's copied context."""
        parent = Event()

        def scan(*args, **kwargs):
            """Simulate a cancellation during FFmpeg execution."""
            parent.set()
            check_cancelled()

        with analysis_cancellation(parent), patch.object(scene, "scan_scene", side_effect=scan):
            with scene.prepare_scene_during_faces(Path("clip"), "mov", 0) as (_, prepared):
                with self.assertRaises(AnalysisCancelled):
                    prepared()
        self.assertFalse(scene.EARLY_SCAN_SLOT.locked())

    def test_audio_and_visual_overlap(self):
        """The caller publishes audio before both the first and all following face previews."""
        ready, visual_running = Event(), Event()
        events = []

        def audio():
            """Block until the caller starts the visual operation."""
            ready.set()
            self.assertTrue(visual_running.wait(2))
            return "audio"

        def visual(send):
            """Require the audio stage to be active at this point."""
            self.assertTrue(ready.wait(2))
            visual_running.set()
            send("visual", 1)
            send("visual", 2)
            return "final"

        result = pipeline.overlap_audio_visual(audio, visual, events.append, lambda phase, n: events.append(n))
        self.assertEqual(result, "final")
        self.assertEqual(events, ["audio", 1, 2])

    def test_audio_failure_precedes_partial_visual(self):
        """Do not publish a face preview after an independent audio stage failed."""
        def audio():
            """Simulate a failed audio classifier."""
            raise ValueError("audio")

        events = []
        with self.assertRaisesRegex(ValueError, "audio"):
            pipeline.overlap_audio_visual(audio, lambda send: send("visual", 1),
                                          events.append, lambda phase, n: events.append(n))
        self.assertEqual(events, [])

    def test_diarization_decides_asr_mode(self):
        """Commit word timing only for nonempty turns and isolate discarded provider details."""
        for turns in ([], [{"startMs": 1}]):
            with self.subTest(turns=turns):
                rendezvous = Event()
                calls = []
                meta = {}

                def diarize(*args):
                    """Require the speculative word recognizer to be active."""
                    self.assertTrue(rendezvous.wait(2))
                    return turns, None

                def decode(wav, output, language, small, words, emit, *, routing):
                    """Tag speculative output and stub the original phrase call."""
                    calls.append(words)
                    rendezvous.set()
                    if words:
                        routing["words"] = True
                    return [words], language

                with patch.object(pipeline, "diarize_audio", side_effect=diarize), \
                     patch.object(pipeline, "decode_speech", side_effect=decode):
                    result = pipeline.overlap_word_asr(Path("clip.wav"), Path("transcript"), "ru",
                                                       None, False, lambda event: None, meta)
                self.assertEqual(result, ([bool(turns)], "ru", turns, None))
                self.assertEqual(meta, {"words": True} if turns else {})
                self.assertEqual(calls, [True] if turns else [True, False])

    def test_cancel_word_decode(self):
        """Cancellation takes precedence over a missing-turn retry."""
        with patch.object(pipeline, "diarize_audio", return_value=([], None)), \
             patch.object(pipeline, "decode_speech", side_effect=AnalysisCancelled) as decode:
            with self.assertRaises(AnalysisCancelled):
                pipeline.overlap_word_asr(Path("clip.wav"), Path("transcript"), "ru",
                                          None, False, lambda event: None, {})
            decode.assert_called_once()
