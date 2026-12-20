"""Exercise local TTS HTTP framing offline without any voice recordings or installed models."""

from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import wave

from voice_studio.synthesis import external_tts as tts


def sample_wav():
    """Generate a tiny mono PCM16 recording at the provider's original rate."""
    data = BytesIO()
    with wave.open(data, "wb") as stream:
        stream.setparams((1, 2, 24000, 0, "NONE", ""))
        stream.writeframes(b"\x10\x03" * 240)
    return data.getvalue()


class FakeSocket:
    """Replace TCP only so http.client still formats the request and parses responses."""

    def __init__(self, content, status=200, headers=b""):
        """Supply a single HTTP response, optionally with redirect or framing headers."""
        self.request = bytearray()
        self.response = f"HTTP/1.1 {status} status\r\n".encode() + headers + b"\r\n" + content

    def sendall(self, data):
        """Collect header and body writes for protocol assertions."""
        self.request.extend(data)

    def makefile(self, mode):
        """Expose a readable buffered response as a socket would."""
        return BytesIO(self.response)

    def close(self):
        """No system resources are held by this fixture."""

    def setsockopt(self, *args):
        """Ignore TCP options for the in-memory connection."""


class ExternalSpeechTests(TestCase):
    def setUp(self):
        """Use an isolated output folder, fake token and deliberately unusable proxy."""
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.output = Path(folder.name) / "take.wav"
        self.enterContext(patch.dict(os.environ, {
            "AG_MEDIA_TTS_BASE_URL": "http://localhost:8000/v1/",
            "AG_MEDIA_TTS_API_KEY": "fixture",
            "http_proxy": "http://proxy.invalid",
        }))
        self.connect = self.enterContext(patch("socket.create_connection"))

    def render(self):
        """Request one known model and saved profile without relying on discovery."""
        return tts.synthesize("Привет!", self.output, model="tts-1", voice="local-id",
                              instructions="calm")

    def test_explicit_local_endpoint(self):
        """None of the invalid URLs may send a request or expose embedded credentials."""
        for url in ("", "http://example.org/v1", "http://127.0.0.1:0/v1", "http://localhost:65536/v1",
                    "http://127.0.0.1@outside/v1", "http://localhost.evil/v1", "http://localhost/v1?q=abc"):
            with self.subTest(url=url), patch.dict(os.environ, AG_MEDIA_TTS_BASE_URL=url):
                self.assertFalse(tts.configured())
                with self.assertRaises(tts.ExternalTTSError):
                    tts.discover()
                with self.assertRaises(tts.ExternalTTSError):
                    self.render()
        self.connect.assert_not_called()

    def test_local_catalog(self):
        """Preserve provider profile IDs even when names collide and strip extra fields."""
        models = FakeSocket(b'{"data":["tts-1",null,"tts-1","qwen","whisper-1",'
                            b'{"id":"asr","kind":"stt"}]}')
        voices = FakeSocket(b'{"voices":[{"voice_id":"a","name":"A","path":"local"},{"id":"b","name":"A"}]}')
        self.connect.side_effect = [models, voices]
        self.assertTrue(tts.configured())
        self.assertEqual(tts.discover(), {
            "models": [{"id": "tts-1", "name": "tts-1"}, {"id": "qwen", "name": "qwen"}],
            "voices": [{"id": "a", "name": "A"}, {"id": "b", "name": "A"}]})
        self.assertIn(b"GET /v1/models ", models.request)
        self.assertIn(b"GET /v1/voices ", voices.request)

    def test_model_metadata_is_bounded(self):
        """Keep valid hints and reject unavailable duplicates and private diagnostics."""
        models = [{"id": "tts", "languages": ["ru", "en-US", "ru", 1, "file:///tmp/x"],
                   "effective_device": "cpu", "supports_cloning": True, "details": "private"},
                  "a", {"id": "a", "available": False}, {"id": "b", "available": False}, "b"]
        self.connect.side_effect = [FakeSocket(json.dumps(models).encode()), FakeSocket(b"", 404)]
        self.assertEqual(tts.discover(), {
            "models": [{"id": "tts", "name": "tts", "languages": ["ru", "en-US"],
                        "effective_device": "cpu", "supports_cloning": True}],
            "voices": [],
        })

    def test_full_catalog_failure(self):
        """An unreachable server must not look like a healthy empty inventory."""
        self.connect.side_effect = [OSError(), FakeSocket(b"invalid")]
        with self.assertRaises(tts.ExternalTTSError):
            tts.discover()

    def test_validated_options(self):
        """Validate saved configuration before allowing a network call."""
        base = {"model": "tts-1", "voice": "alloy"}
        self.assertEqual(tts.validated_options(base), {**base, "instructions": ""})
        for speed in (0, True, 4.1, "fast", float("nan")):
            with self.subTest(speed=speed), self.assertRaises(ValueError):
                tts.validated_options({**base, "speed": speed})
        boundary = {"model": "m" * 128, "voice": "v" * 128, "instructions": "a" * 500}
        self.assertEqual(tts.validated_options(boundary), boundary)
        for invalid in (None, [], {}, {"model": "x"}, {**base, "seed": 1}, {**base, "model": 1},
                        {**base, "instructions": "a" * 501}, {**base, "instructions": None},
                        {**base, "model": "x" * 129}, {**base, "voice": []}, {**base, "voice": "x" * 129}):
            with self.subTest(data=invalid), self.assertRaises(ValueError):
                tts.validated_options(invalid)
        self.connect.assert_not_called()

    def test_no_implicit_endpoint(self):
        """An API key alone must never enable a default local server."""
        with patch.dict(os.environ, {"AG_MEDIA_TTS_API_KEY": "fixture"}, clear=True):
            self.assertFalse(tts.configured())
            with self.assertRaises(tts.ExternalTTSError):
                tts.discover()
            with self.assertRaises(tts.ExternalTTSError):
                self.render()
        self.connect.assert_not_called()

    def test_ipv6_without_credentials(self):
        """Use an explicit IPv6 endpoint without making up a bearer token."""
        sock = FakeSocket(sample_wav())
        self.connect.return_value = sock
        with patch.dict(os.environ, {"AG_MEDIA_TTS_BASE_URL": "http://[::1]:4000/v1"}, clear=True):
            self.render()
        self.assertEqual(self.connect.call_args.args[0], ("::1", 4000))
        self.assertNotIn(b"Authorization", sock.request)

    def test_local_speech_request_and_response(self):
        """Send just the expected model inputs and preserve sample rate and bytes."""
        audio = sample_wav()
        sock = FakeSocket(audio)
        self.connect.return_value = sock
        self.assertEqual(self.render(), self.output)
        self.assertEqual(self.connect.call_args.args[0], ("127.0.0.1", 8000))
        headers, body = sock.request.split(b"\r\n\r\n", 1)
        self.assertIn(b"POST /v1/audio/speech ", headers)
        self.assertIn(b"Authorization: Bearer fixture", headers)
        self.assertEqual(json.loads(body), {"model": "tts-1", "voice": "local-id", "input": "Привет!",
                                            "response_format": "wav", "instructions": "calm"})
        self.assertEqual(self.output.read_bytes(), audio)

    def test_manual_ids_without_optional_catalog(self):
        """OpenAI-compatible servers may reject language extensions and list no voices."""
        sock = FakeSocket(sample_wav())
        self.connect.side_effect = [FakeSocket(b"invalid"), FakeSocket(b"[]"), sock]
        with patch.dict(os.environ, AG_MEDIA_TTS_API_KEY=""):
            self.assertEqual(tts.discover(), {"models": [], "voices": []})
            self.render()
        self.assertNotIn(b"language", sock.request)
        self.assertNotIn(b"seed", sock.request)
        self.assertIn(b'"instructions": "calm"', sock.request)
        self.assertNotIn(b"Authorization", sock.request)

    def test_file_paths_and_remote_voices_are_rejected(self):
        """Only provider IDs may reach the voice field."""
        for voice in ("https://outside/clip.wav", "/tmp/input.wav", "../input.wav", r"C:\input.wav"):
            with self.subTest(voice=voice), self.assertRaises(tts.ExternalTTSError):
                tts.synthesize("text", self.output, model="tts-1", voice=voice)
        self.connect.assert_not_called()

    def test_failure_does_not_replace_take(self):
        """Reject redirects, leaked diagnostics, invalid WAV and oversized or incomplete bodies."""
        self.output.write_bytes(b"first")
        for sock in (FakeSocket(b"", 307, b"Location: http://outside\r\n"),
                     FakeSocket(b"fixture", 403), FakeSocket(b"not wav"), FakeSocket(sample_wav()[:-2]),
                     FakeSocket(sample_wav(), 200, b"Content-Length: 99999999\r\n"),
                     FakeSocket(sample_wav(), 200, b"Content-Length: 1234\r\n")):
            self.connect.reset_mock()
            self.connect.return_value = sock
            with self.assertRaises(tts.ExternalTTSError) as exc:
                self.render()
            self.assertNotIn("fixture", str(exc.exception))
            self.assertEqual(self.connect.call_count, 1)
            self.assertEqual(self.output.read_bytes(), b"first")
