"""Keep transcript inputs, progress and native output order across performance modes."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import patch

from voice_studio.speech.media_transcript import analyze_detail_layers, can_overlap_detail_layers, recognize_and_diarize
from voice_studio.speech.recognition import translate_clips


class RecognitionPerformanceTests(TestCase):
    def test_parallel_scene_reads_the_face_timeline_without_sharing_mutations(self):
        started = Event()
        evidence = {"timeline": {"frames": [[1]]}}

        def scene(source, work, captured, sampling, emit, publish_mosaic=None):
            self.assertIsNot(evidence, captured)
            self.assertIs(evidence["timeline"], captured["timeline"])
            started.set()
            return {"status": "ok"}

        def people(source, work, target, **kwargs):
            self.assertTrue(started.wait(timeout=3))
            target["personLayer"] = {"frames": [1]}

        with (patch.dict(os.environ, {"VOICE_VIDEO_PARALLEL": "1"}), patch('voice_studio.speech.media_transcript.host_threads', return_value=8),
              patch('voice_studio.speech.media_transcript.collect_scene', side_effect=scene),
              patch('voice_studio.speech.media_transcript.attach_person_evidence', side_effect=people)):
            result = analyze_detail_layers(Path("source"), Path("work"), evidence, body=True, gaze=True,
                                           scene=True, object_sampling="basic", emit=lambda event: None)
        self.assertEqual(result, {"status": "ok"})
        self.assertEqual(evidence["personLayer"], {"frames": [1]})

    def test_automatic_details_respects_host_budget_and_preserves_explicit_override(self):
        with (patch.dict(os.environ, {}, clear=True),
              patch('voice_studio.speech.media_transcript.pilot_resources', return_value=None),
              patch('voice_studio.speech.media_transcript.host_threads', return_value=14),
              patch('voice_studio.speech.media_transcript.host_memory_mib', return_value=49152),
              patch('voice_studio.speech.media_transcript.is_replacement', return_value=False) as replacement):
            self.assertTrue(can_overlap_detail_layers())
            self.assertTrue(can_overlap_detail_layers(gaze=True))
            with patch('voice_studio.speech.media_transcript.host_memory_mib', return_value=16384):
                self.assertTrue(can_overlap_detail_layers())
                self.assertFalse(can_overlap_detail_layers(gaze=True))
            with patch('voice_studio.speech.media_transcript.host_threads', return_value=8):
                self.assertFalse(can_overlap_detail_layers())
            with patch('voice_studio.speech.media_transcript.host_memory_mib', return_value=12288):
                self.assertFalse(can_overlap_detail_layers())
            replacement.return_value = True
            self.assertFalse(can_overlap_detail_layers())
            self.assertFalse(can_overlap_detail_layers(gaze=True))
            with patch.dict(os.environ, {"VOICE_VIDEO_PARALLEL": "1"}):
                self.assertTrue(can_overlap_detail_layers(gaze=True))
            with patch.dict(os.environ, {"VOICE_VIDEO_PARALLEL": "0"}):
                self.assertFalse(can_overlap_detail_layers())

    def test_offline_small_thread_budget_leaves_live_and_explicit_requests_alone(self):
        """Use spare cores only for the built-in offline Small pass on large hosts."""
        from voice_studio.speech import media_transcript as media

        with (patch.dict(os.environ, {}, clear=True),
              patch.object(media, "host_threads", return_value=14) as cores,
              patch.object(media, "host_memory_mib", return_value=49152),
              patch.object(media, "is_replacement", return_value=False) as replacement,
              patch.object(media, "recognize_file", return_value=[]) as decode):
            def threads(routing, budget=None):
                """Read the actual options passed to the decoder."""
                media.decode_speech("in", "out", "en", True, False, lambda event: None, budget, routing=routing)
                return decode.call_args.kwargs.get("threads")

            self.assertEqual(threads({}), 8)
            self.assertEqual(threads({}, 3), 3)
            self.assertIsNone(threads(None))
            with patch.dict(os.environ, {"VOICE_ASR_PARALLEL": "0"}):
                self.assertIsNone(threads({}))
            replacement.return_value = True
            self.assertIsNone(threads({}))
            replacement.return_value = False
            cores.return_value = 8
            self.assertIsNone(threads({}))

    def test_small_and_sherpa_overlap_without_changing_either_input(self):
        ready = Event()
        turns = [{"startMs": 0, "endMs": 2000, "speaker": 1}]

        def diarize(wav, count):
            self.assertTrue(ready.wait(timeout=3), "Whisper must start before diarization completes")
            return turns

        def decode(wav, output, language, *, words, timeout, model):
            self.assertFalse(words)
            ready.set()
            return [{"text": "Строка"}]

        events = []
        with (patch.dict(os.environ, {"VOICE_ASR_PARALLEL": "1"}), patch('voice_studio.speech.media_transcript.os.cpu_count', return_value=8),
              patch('voice_studio.speech.media_transcript.detect_turns', side_effect=diarize),
              patch('voice_studio.speech.media_transcript.recognize_file', side_effect=decode)):
            result = recognize_and_diarize(Path("input.wav"), Path("output"), "ru", True, True, None, False,
                                           events.append)
        self.assertEqual(result, ([{"text": "Строка"}], "ru", turns, None))
        self.assertCountEqual([(event["stage"], event["state"]) for event in events],
                              [("diarization", "running"), ("diarization", "done"),
                               ("whisper", "running"), ("whisper", "done")])

    def test_translation_batch_keeps_file_order_and_defers_to_single_mode_by_default(self):
        def run(command, **kwargs):
            for index, flag in enumerate(command):
                if flag == "-of":
                    prefix = Path(command[index + 1])
                    prefix.with_suffix(".json").write_text(json.dumps({"transcription": [{"text": prefix.name}]}))

        with TemporaryDirectory() as folder:
            clips = [Path(folder) / name for name in ["second.wav", "first.wav"]]
            with patch('voice_studio.speech.recognition.ready', return_value=True), patch('voice_studio.speech.recognition.subprocess.run', side_effect=run) as call:
                with patch.dict(os.environ, {"VOICE_DUB_BATCH": "1"}):
                    self.assertEqual(translate_clips(clips, "ru"), ["second", "first"])
                self.assertEqual(call.call_count, 1)
                call.reset_mock()
                with patch.dict(os.environ, {"VOICE_DUB_BATCH": "0"}):
                    self.assertEqual(translate_clips(clips, "ru"), ["second", "first"])
                self.assertEqual(call.call_count, 2)
