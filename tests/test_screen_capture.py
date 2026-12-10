"""Test the shared capture clock, saved-pair boundary and native PCM contract."""

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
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

    def test_visual_analysis_can_probe_a_recording_without_audio(self):
        """A screen-only capture has no audio offset and can proceed to visual analysis."""
        with patch.object(media_transcript.subprocess, "check_output",
                          return_value=b'{"streams":[],"format":{"start_time":"0.000000"}}'):
            self.assertEqual(media_transcript.audio_offset(self.video), 0)


if __name__ == "__main__":
    unittest.main()
