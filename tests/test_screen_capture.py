"""Test the shared capture clock, saved-pair boundary and native PCM contract."""

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
import wave

from voice_studio.app import screen_capture
from voice_studio.speech import media_transcript

SESSION = "ab" * 16


def pcm(channels=1):
    """Return a small exact WAV with a selectable layout."""
    data = io.BytesIO()
    with wave.open(data, "wb") as target:
        target.setparams((channels, 2, 16_000, 0, "NONE", ""))
        target.writeframes(b"\x00\x01" * channels * 8000)
    return data.getvalue()


class ScreenCaptureTests(unittest.TestCase):
    """Verify separate source cues remain independent when timestamps overlap."""

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.folder = self.root / "screen-recordings" / SESSION
        self.folder.mkdir(parents=True)
        self.video = self.folder / "screen.mov"
        self.video.touch()
        self.transcript = self.folder / "transcript.json"

    def test_joint_analysis_uses_saved_transcript_and_measured_video_timestamps(self):
        """The backend joins overlapping sources and actual OCR without retranscribing the movie."""
        self.transcript.write_text(json.dumps({
            "version": 1,
            "session": SESSION,
            "segments": [
                {"source": "microphone", "startMs": 1600, "endMs": 2600, "text": "What do you see?"},
                {"source": "system", "startMs": 1000, "endMs": 2200, "text": "Hello"},
            ],
            "screenUpdates": [{"startMs": 1320, "text": "One-frame banner"},
                              {"startMs": 2400, "text": "Studio · laptop"}],
        }))
        observation = {"shot": 1, "text": [{"text": "Studio"}], "objects": [{"label": "laptop"}]}
        scene = {"status": "ok", "frames": [
            {**observation, "timeMs": 1200}, {**observation, "timeMs": 1500},
            {**observation, "shot": 2, "timeMs": 2400},
        ]}
        with patch.object(screen_capture, "transcribe_uploaded_media",
                          return_value={"durationMs": 3000, "sceneEvidence": scene}) as video:
            report = screen_capture.analyze_screen_recording(self.root, SESSION)

        video.assert_called_once_with(self.root, "auto", self.video, scene=True, selected_stages=("scene",))
        self.assertEqual(report["visualStatus"], "ok")
        self.assertEqual([(row["startMs"], row["source"], row["text"]) for row in report["rows"]], [
            (1000, "system", "Hello"), (1200, "screen", "Studio · laptop"),
            (1320, "screen", "One-frame banner"),
            (1600, "microphone", "What do you see?"), (2400, "screen", "Studio · laptop"),
        ])

    def test_rejects_external_paths_and_mismatched_transcript(self):
        """An identifier selects two files in Studio only, with a matching session document."""
        with self.assertRaises(ValueError):
            screen_capture.recording_paths(self.root, "../" + SESSION)
        external = self.root / "unrelated.json"
        external.write_text("{}")
        self.transcript.symlink_to(external)
        with self.assertRaises(ValueError):
            screen_capture.recording_paths(self.root, SESSION)
        self.transcript.unlink()
        self.transcript.write_text(json.dumps({"version": 1, "session": "cd" * 16, "segments": []}))
        with self.assertRaises(ValueError):
            screen_capture.read_transcript(self.transcript, SESSION)

    def test_pcm_is_bounded_and_asr_offsets_are_in_the_recording_clock(self):
        """Pass the requested capture offset into the real live-ASR adapter."""
        expected = {"text": "Hello", "startMs": 1230, "endMs": 1600}
        with patch.object(screen_capture, "transcribe_chunk", return_value=([expected], 500, [], 10)) as asr:
            self.assertEqual(screen_capture.recognize_screen_audio(pcm(), 1200, "en"), {"segments": [expected]})
            self.assertEqual(asr.call_args.args[1:3], (1200, "en"))
            with self.assertRaises(ValueError):
                screen_capture.recognize_screen_audio(pcm(channels=2), 1200, "en")
            self.assertEqual(asr.call_count, 1)

    def test_failed_asr_returns_error_instead_of_saving_a_false_silent_window(self):
        """The panel can keep the WAV for retry when recognition is unavailable."""
        with patch.object(screen_capture, "transcribe_chunk", return_value=([], 500, ["Unavailable"], 0)):
            with self.assertRaisesRegex(ValueError, "Unavailable"):
                screen_capture.recognize_screen_audio(pcm(), 0, "auto")

    def test_readable_names_require_unique_full_id_and_matching_manifest(self):
        """Keep old sessions readable and reject duplicate or forged suffixes."""
        self.transcript.write_text(json.dumps({"version": 1, "session": SESSION}))
        named = self.folder.with_name(f"2026-12-11 13.00.00 — Окно — Привет [{SESSION}]")
        self.folder.rename(named)
        self.assertEqual(screen_capture.recording_paths(self.root, SESSION)[0], named / "screen.mov")
        duplicate = named.with_name(f"Повтор [{SESSION}]")
        duplicate.mkdir()
        with self.assertRaises(ValueError):
            screen_capture.recording_paths(self.root, SESSION)
        duplicate.rmdir()
        (named / "transcript.json").write_text(json.dumps({"version": 1, "session": "ff" * 16}))
        with self.assertRaises(ValueError):
            screen_capture.recording_paths(self.root, SESSION)

    def test_capture_options_apply_to_recognition_only(self):
        """Send a filtered ASR copy to the chosen Russian model and preserve input for replay."""
        def clean(path, frames, level):
            self.assertEqual((path.read_bytes(), frames, level), (pcm(), 8000, 1))
            return path.with_name("clean.wav")

        with patch.object(screen_capture, "clean_recognition_copy", side_effect=clean), \
                patch.object(screen_capture, "transcribe_chunk", return_value=([], 500, [], 10)) as asr:
            screen_capture.recognize_screen_audio(pcm(), 100, "auto", model="gigaam-v4", cleanup=1)
            self.assertEqual(asr.call_args.args[0].name, "clean.wav")
            self.assertEqual(asr.call_args.args[1:3], (100, "ru"))
            self.assertEqual(asr.call_args.kwargs["model_id"], "gigaam-v4")
            for invalid in ({"model": "../file"}, {"cleanup": -1}, {"cleanup": 5}):
                with self.assertRaises(ValueError):
                    screen_capture.recognize_screen_audio(pcm(), 0, "auto", **invalid)
            self.assertEqual(asr.call_count, 1)

    def test_speakers_and_asr_use_the_same_clean_copy(self):
        """A noisy original must not seed the voice profiles when cleanup is enabled."""
        def clean(path, frames, level):
            output = path.with_name("clean.wav")
            output.write_bytes(pcm())
            return output

        labels = Mock()
        labels.label.return_value = ([], None)
        with (patch.object(screen_capture, "clean_recognition_copy", side_effect=clean),
              patch("voice_studio.speech.live_speakers.segment_live_speakers", return_value=([], None)) as turns,
              patch.object(screen_capture, "transcribe_chunk", return_value=([{"text": "test"}], 500, [], 10)) as asr):
            for level, expected in [(0, "capture.wav"), (3, "clean.wav")]:
                screen_capture.recognize_screen_audio(pcm(), 0, "ru", labels=labels, session=SESSION,
                                                      source="microphone", cleanup=level, model="gigaam-v4")
                selected = asr.call_args.args[0]
                self.assertEqual(selected.name, expected)
                self.assertEqual(turns.call_args.args[0], selected)
                self.assertEqual(labels.label.call_args.args[0], selected)

    def test_strong_profile_handles_local_and_fallback_filters(self):
        """Flush the filter delay at each window end and leave lower strengths unchanged."""
        for present in (False, True):
            with TemporaryDirectory() as work:
                folder = Path(work)
                model = folder / "test.rnnn"
                if present:
                    model.touch()
                with patch("voice_studio.audio.audio_processing.DENOISE_MODEL", model):
                    effect = screen_capture.noise_filter(folder, 3)
                delay = 1680 if present else 1200
                self.assertIn(f"apad=pad_len={delay}", effect)
                self.assertIn(f"atrim=start_sample={delay}", effect)
                self.assertIn("agate=", effect)
                self.assertEqual("arnndn" in effect, present)
        with patch("voice_studio.audio.audio_processing.DENOISE_MODEL", self.folder / "absent"):
            self.assertEqual(screen_capture.noise_filter(self.folder, 2), "afftdn=nr=8:nf=-36")

    def test_isolation_precedes_speaker_labels_and_asr(self):
        """Pass the original playback to the microphone, but only clean samples to recognition."""
        from voice_studio.app.capture_isolation import CaptureReference

        refs = CaptureReference()
        raw = pcm()[44:]
        cleaned = bytes(len(raw))

        def recognize(path, *args, **kwargs):
            with wave.open(str(path)) as stream:
                self.assertEqual(stream.readframes(8000), cleaned)
            return {"segments": []}

        with patch("voice_studio.app.capture_isolation.isolate_block", return_value=(cleaned, "mrx")) as block, \
                patch.object(screen_capture, "recognize_labeled_audio", side_effect=recognize):
            for source, start in (("system", 100), ("microphone", 120)):
                result = screen_capture.recognize_screen_audio(
                    pcm(), start, "ru", labels=Mock(), session=SESSION, source=source, cleanup=4, references=refs)
                self.assertEqual(result["isolation"], "mrx")
            block.assert_called_with(raw, raw[640:] + bytes(640))

    def test_isolated_export_reports_fallback_without_overwriting_original(self):
        """Publish the alternate audio alongside the saved video, including partial model availability."""
        self.transcript.write_text(json.dumps({"session": SESSION, "version": 1, "cleanup": 4,
                                               "sources": ["microphone"]}))
        self.video.write_bytes(b"original")

        def export(movie, sources, folder):
            self.assertEqual((movie, sources), (self.video, ["microphone"]))
            (folder / "clean.m4a").write_bytes(b"voice")
            return True

        with patch("voice_studio.app.capture_archive.write_isolated_audio", side_effect=export):
            self.assertEqual(screen_capture.save_clean_audio(self.root, SESSION), {"saved": True, "fallback": True})
        self.assertEqual(self.video.read_bytes(), b"original")
        self.assertEqual((self.folder / "clean.m4a").read_bytes(), b"voice")

    def test_listening_copy_preserves_inputs_and_never_publishes_a_failed_export(self):
        """Keep both streams, protect the original and discard any incomplete cleaned files."""
        self.transcript.write_text(json.dumps({"session": SESSION, "version": 1, "cleanup": 0}))
        self.video.write_bytes(b"original")
        audio = self.video.with_name("audio.mov")
        self.video.rename(audio)

        def export(args, cwd, timeout):
            self.assertEqual(args[args.index("-map") + 1], "0:a")
            self.assertEqual(args[args.index("-i") + 1], str(audio))
            (cwd / "clean.m4a").write_bytes(b"cleaned")

        with patch("voice_studio.synthesis.engines.ffmpeg", side_effect=ValueError("interrupted")):
            with self.assertRaises(ValueError):
                screen_capture.save_clean_audio(self.root, SESSION)
        self.assertFalse((self.folder / "clean.m4a").exists())
        with patch("voice_studio.synthesis.engines.ffmpeg", side_effect=export) as ffmpeg:
            for _ in range(2):
                self.assertEqual(screen_capture.save_clean_audio(self.root, SESSION), {"saved": True})
            self.assertEqual(ffmpeg.call_count, 1)
        self.assertEqual(audio.read_bytes(), b"original")
        self.assertEqual((self.folder / "clean.m4a").read_bytes(), b"cleaned")

    def test_visual_analysis_can_probe_a_recording_without_audio(self):
        """A screen-only capture has no audio offset and can proceed to visual analysis."""
        with patch.object(media_transcript.subprocess, "check_output",
                          return_value=b'{"streams":[],"format":{"start_time":"0.000000"}}'):
            self.assertEqual(media_transcript.audio_offset(self.video), 0)


if __name__ == "__main__":
    unittest.main()
