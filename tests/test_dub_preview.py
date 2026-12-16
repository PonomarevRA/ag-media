"""Verify one-utterance previews independently of a particular installed speech model."""

from http.client import HTTPConnection
from io import BytesIO
import json
from pathlib import Path
from shutil import which
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch
import wave

from voice_studio.app.server import Handler, StudioServer
from voice_studio.synthesis import dub_preview as preview
from voice_studio.synthesis import video_dub as dub


class PreviewTests(TestCase):
    """Require validation before speech generation and the same lease as a full export."""

    def setUp(self):
        """Use a distinguishable earlier utterance followed by the actual translation slot."""
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.source = self.folder / "media"
        self.cue = dict(startMs=1000, endMs=2000, speaker=3, sourceText="Ответ", englishText="Answer", tempo=1)
        self.metadata = dict(sourceLanguage="ru", dubLanguage="en", cues=[self.cue])
        self.enterContext(patch.object(dub, "dub_provider", return_value="qwen"))
        self.enterContext(patch.object(dub, "ready", return_value=True))
        self.generate = self.enterContext(patch.object(dub, "generate", side_effect=self.generate_tone))
        with dub.open_pcm(self.source) as audio:
            audio.writeframes(b"\x00\x01" * dub.RATE + b"\x00\x02" * dub.RATE)

    def generate_tone(self, model, job, demo):
        """Replace just inference, letting the real renderer decode and fit a half-second take."""
        self.job = job
        self.prompt = Path(job["references"][0]["path"]).read_bytes()
        with dub.open_pcm(job["output"]) as audio:
            audio.writeframes(b"\x00\x03" * (dub.RATE // 2))

    def build(self, **options):
        """Hold the synthetic source and workspace constant across attempts."""
        return preview.build_dub_preview(self.source, self.metadata, self.folder, **options)

    def test_no_batch_or_concurrent_export(self):
        """Reject multi-cue uploads and leave an existing export's lease intact."""
        with self.assertRaisesRegex(ValueError, "одну реплику"):
            preview.build_dub_preview(self.source, {**self.metadata, "cues": [self.cue] * 2}, self.folder)
        with dub.SLOT, self.assertRaisesRegex(ValueError, "другая дорожка"):
            self.build()
        self.generate.assert_not_called()

    def test_unassigned_speaker_cannot_borrow_a_profile_or_another_line(self):
        """Missing labels must not silently join two unidentified speakers."""
        self.cue.pop("speaker")
        with self.assertRaisesRegex(ValueError, "укажи спикера"):
            self.build(voice_prompts={1: {}})
        self.metadata["referenceCue"] = dict(startMs=0, endMs=1000, sourceText="Вопрос", speaker=1)
        with self.assertRaisesRegex(ValueError, "укажи спикера"):
            self.build()
        self.generate.assert_not_called()

    @skipUnless(which("ffmpeg") and which("ffprobe"), "Requires FFmpeg")
    def test_unassigned_speaker_can_preview_only_its_own_clear_line(self):
        """Preview without diarization leaves the source and export validations unchanged."""
        self.cue["speaker"] = None
        self.build()
        self.assertIsNone(self.cue["speaker"])
        self.assertEqual(self.job["references"][0]["text"], self.cue["sourceText"])
        with self.assertRaisesRegex(ValueError, "спикера"):
            dub.clean_cues(self.metadata, 2000)
        self.cue["overlap"] = True
        with self.assertRaisesRegex(ValueError, "перекрывающуюся"):
            self.build()
        self.generate.assert_called_once()

    def test_invalid_cue_and_wrong_profile_release_slot(self):
        """Repeated invalid requests must release the slot without reaching a decoder."""
        info = {"durationMs": 200_000, "streams": [{"kind": "audio"}]}
        with patch.object(preview, "probe_source", return_value=info):
            with self.assertRaisesRegex(ValueError, "Профиль"):
                self.build(voice_prompts={4: {}})
            self.cue["englishText"] = " "
            with self.assertRaisesRegex(ValueError, "текст"):
                self.build()
            self.cue.update(englishText="Test", endMs=180_000)
            with self.assertRaisesRegex(ValueError, "двух минут"):
                self.build()
            info["streams"] = []
            with self.assertRaisesRegex(ValueError, "звуковой дорожки"):
                self.build()
        self.generate.assert_not_called()

    @skipUnless(which("ffmpeg") and which("ffprobe"), "Requires FFmpeg")
    def test_short_cue_uses_earlier_same_speaker_reference(self):
        """A short reply can borrow a longer line without leaking another speaker's voice."""
        self.cue.update(endMs=1600, spokenText="Reviewed")
        self.metadata["referenceCue"] = dict(startMs=0, endMs=1000, sourceText="Вопрос", speaker=4)
        with self.assertRaisesRegex(ValueError, "того же спикера"):
            self.build()
        self.metadata["referenceCue"]["speaker"] = 3
        self.build()
        self.generate.assert_called_once()
        self.assertEqual(self.job["text"], "Reviewed")
        self.assertEqual(self.job["references"][0]["text"], "Вопрос")
        with wave.open(BytesIO(self.prompt)) as source:
            self.assertEqual(source.readframes(1), b"\x00\x01")

    @skipUnless(which("ffmpeg") and which("ffprobe"), "Requires FFmpeg")
    def test_saved_voice_uses_assigned_reference(self):
        """An explicit profile can cover a slot too short for automatic voice extraction."""
        self.cue.update(endMs=1700)
        prompt = {"path": str(self.source), "text": "Образец", "profileVersion": 7}
        self.build(voice_prompts={3: prompt})
        self.assertEqual(self.job["references"], [prompt])

    @skipUnless(which("ffmpeg") and which("ffprobe"), "Requires FFmpeg")
    def test_preview_http_returns_trimmed_wav(self):
        """Exercise the real overlay framing, isolated upload, cue timing and WAV response."""
        with StudioServer(("127.0.0.1", 0), Handler) as server:
            server.studio = SimpleNamespace(root=self.folder)
            worker = Thread(target=server.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
            worker.start()
            conn = HTTPConnection("127.0.0.1", server.server_port, timeout=10)
            try:
                layer = json.dumps(self.metadata).encode()
                headers = {"Origin": f"http://127.0.0.1:{server.server_port}", "X-Voice-Studio": "1"}
                body = len(layer).to_bytes(4, "big") + layer + self.source.read_bytes()
                conn.request("POST", "/api/video-dub-preview?lang=ru", body, headers)
                response = conn.getresponse()
                blob = response.read()
                self.assertEqual(response.status, 200, blob[:300])
                self.assertEqual(response.getheader("Content-Type"), "audio/wav")
            finally:
                conn.close()
                server.shutdown()
                worker.join(timeout=5)
        self.generate.assert_called_once()
        self.assertEqual(self.job["text"], "Answer")
        self.assertEqual(self.job["language"], "en")
        with wave.open(BytesIO(self.prompt)) as source:
            self.assertEqual(source.getnframes(), dub.RATE)
            self.assertEqual(source.readframes(1), b"\x00\x02")
        with wave.open(BytesIO(blob)) as take:
            self.assertEqual((take.getnchannels(), take.getframerate()), (1, dub.RATE))
            self.assertEqual(take.getnframes(), dub.RATE // 2)
