"""Exercise VoiceStudio HTTP framing offline without any voice recordings or installed models."""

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
            "AG_MEDIA_TTS_BASE_URL": "http://localhost:3900/v1/",
            "AG_MEDIA_TTS_API_KEY": "fixture",
            "AG_MEDIA_TTS_PROTOCOL": "voicestudio",
            "http_proxy": "http://proxy.invalid",
        }))
        self.connect = self.enterContext(patch("socket.create_connection"))

    def render(self, seed=None):
        """Request one known model and saved profile without relying on discovery."""
        return tts.synthesize("Привет!", self.output, model="tts-1", voice="local-id",
                              language="ru", instructions="calm", seed=seed)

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

    def test_voice_studio_catalog(self):
        """Preserve provider profile IDs even when names collide and strip extra fields."""
        models = FakeSocket(b'{"data":["tts-1",null,"tts-1","qwen","whisper-1",'
                            b'{"id":"asr","voicestudio":{"kind":"stt"}}]}')
        voices = FakeSocket(b'{"voices":[{"voice_id":"a","name":"A","path":"local"},{"id":"b","name":"A"}]}')
        missing = FakeSocket(b"", 404)
        self.connect.side_effect = [missing, models, voices]
        self.assertTrue(tts.configured())
        self.assertEqual(tts.discover(), {
            "models": [{"id": "tts-1", "name": "tts-1"}, {"id": "qwen", "name": "qwen"}],
            "voices": [{"id": "a", "name": "A"}, {"id": "b", "name": "A"}]})
        self.assertIn(b"GET /v1/models ", models.request)
        self.assertIn(b"GET /v1/audio/voices ", missing.request)
        self.assertIn(b"GET /v1/voices ", voices.request)

    def test_voice_studio_inventory_in_one_request(self):
        """One successful native inventory supplies both profiles and installed engines."""
        inventory = FakeSocket(b'{"engines":[{"id":"qwen","name":"Qwen","available":true},'
                               b'{"id":"offline","available":false}],"voices":[{"voice_id":"saved"}]}')
        self.connect.side_effect = [inventory]
        self.assertEqual(tts.discover(), {"models": [{"id": "qwen", "name": "Qwen", "available": True}],
                                          "voices": [{"id": "saved", "name": "saved"}]})
        self.assertIn(b"GET /v1/audio/voices ", inventory.request)
        self.connect.assert_called_once()

    def test_native_capabilities_are_separate_and_bounded(self):
        """Probe success does not imply active selection, installed weights or loaded memory."""
        inventory = {
            "engines": [
                {"id": "omni", "display_name": "OmniVoice", "available": True, "supports_cloning": True,
                 "supports_instruct": False, "instruct_vocabulary": "tags", "supports_emotion": False,
                 "catalogue_language_codes": ["ru", "en-US", "ru", 1, None, "file:///tmp/x"],
                 "effective_device": "cpu", "routing_status": "cpu_fallback",
                 "execution_evidence": {"evidence_state": "not_loaded"}, "setup_snippet": "secret"},
                {"id": "alternative", "installed": True, "active": False, "supports_cloning": None,
                 "execution_evidence": {"evidence_state": "subprocess_loaded_provider_unreported"},
                 "preset_voices": ["one", "/tmp/bad.wav", "two"], "default_voice": "two"},
                {"id": "unknown", "available": "yes", "active": 1, "loaded": None,
                 "execution_evidence": {"evidence_state": "probe_error"}, "effective_device": "file:///tmp/x"},
            ],
            "voices": [{"voice_id": "id", "language": "ru", "type": "profile", "path": "/tmp/input.wav"},
                       {"voice_id": "alloy", "type": "openai_alias", "language": None}],
        }
        self.connect.side_effect = [FakeSocket(json.dumps(inventory).encode())]
        self.assertEqual(tts.discover(), {
            "models": [
                {"id": "omni", "name": "OmniVoice", "available": True, "supports_cloning": True,
                 "supports_instruct": False, "instruct_vocabulary": "tags", "supports_emotion": False,
                 "languages": ["ru", "en-US"], "effective_device": "cpu", "routing_status": "cpu_fallback",
                 "loaded": False},
                {"id": "alternative", "name": "alternative", "installed": True, "active": False,
                 "loaded": True, "preset_voices": ["one", "two"], "default_voice": "two"},
                {"id": "unknown", "name": "unknown"}],
            "voices": [{"id": "id", "name": "id", "language": "ru", "type": "profile"},
                       {"id": "alloy", "name": "alloy", "type": "openai_alias"}],
        })

    def test_native_variants_are_bounded_engine_metadata(self):
        """Only safe, distinct variants survive, even when the selection is outside the list."""
        variants = [None, {"key": "../bad"}, {"key": "base", "label": "Base", "repo_id": "org/Base",
                                             "path": "/tmp/private"}, {"key": "base", "label": "Duplicate"},
                    {"key": "fallback", "label": "x" * 257, "repo_id": "file:///tmp/private"}]
        variants.extend({"key": str(index)} for index in range(70))
        engines = [{"id": "tts", "active_model_id": "org/Custom", "curated_models": variants},
                   {"id": "other", "active_model_id": "/tmp/bad", "curated_models": {}}]
        self.connect.side_effect = [FakeSocket(json.dumps({"engines": engines, "voices": ["alloy"]}).encode())]
        model, other = tts.discover()["models"]
        self.assertEqual(other, {"id": "other", "name": "other"})
        self.assertEqual(model["active_model_id"], "org/Custom")
        self.assertEqual(len(model["curated_models"]), 64)
        self.assertEqual(model["curated_models"][:2], [
            {"key": "base", "label": "Base", "repo_id": "org/Base"},
            {"key": "fallback", "label": "fallback"},
        ])
        self.connect.assert_called_once()

    def test_all_unavailable_cannot_be_revived_by_fallback(self):
        """Explicitly unavailable engines override aliases and duplicate entries in either order."""
        rows = ["a", {"id": "a", "available": False}, {"id": "b", "routing_status": "unavailable"}, "b"]
        response = FakeSocket(json.dumps({"engines": rows, "voices": ["alloy"]}).encode())
        self.connect.side_effect = [response, FakeSocket(b'{"data":["a","b","tts-1"]}')]
        self.assertEqual(tts.discover()["models"], [])
        self.connect.assert_called_once()

    def test_fallback_does_not_infer_engine_readiness(self):
        """An alias can route to an active engine without identifying the engine itself."""
        models = FakeSocket(b'{"data":[{"id":"tts-1","voicestudio":{"kind":"tts","alias_for_active_engine":true}},'
                            b'{"id":"offline","available":false},{"id":"cpu","routing_status":"unavailable"}]}')
        self.connect.side_effect = [FakeSocket(b'{"voices":["alloy"]}'), models]
        self.assertEqual(tts.discover()["models"], [{"id": "tts-1", "name": "tts-1"}])

    def test_full_catalog_failure(self):
        """An unreachable server must not look like a healthy empty inventory."""
        self.connect.side_effect = [OSError(), FakeSocket(b"invalid"), FakeSocket(b"", 404)]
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

    def test_voice_studio_defaults(self):
        """Only explicit discovery or synthesis connects to the VoiceStudio quickstart port."""
        profiles = FakeSocket(b'{"data":[{"voice_id":"saved-1","name":"One"}]}')
        speech = FakeSocket(sample_wav())
        self.connect.side_effect = [profiles, FakeSocket(b"[]"), speech]
        with patch.dict(os.environ, {}, clear=True):
            self.assertTrue(tts.configured())
            self.connect.assert_not_called()
            self.assertEqual(tts.discover()["voices"], [{"id": "saved-1", "name": "One"}])
            tts.synthesize("Привет!", self.output, model="tts-1", voice="alloy", language="ru")
        self.assertIn(b"GET /v1/audio/voices ", profiles.request)
        self.assertIn(b"Authorization: Bearer local", speech.request)
        self.assertEqual(self.connect.call_args.args[0], ("127.0.0.1", 3900))
        payload = json.loads(speech.request.split(b"\r\n\r\n", 1)[1])
        self.assertEqual((payload["model"], payload["voice"]), ("tts-1", "alloy"))
        self.assertNotIn("seed", payload)

    def test_keys_are_scoped_to_provider(self):
        """A custom override must not inherit another local service's token."""
        first, second = FakeSocket(sample_wav()), FakeSocket(sample_wav())
        self.connect.side_effect = [first, second]
        with patch.dict(os.environ, {"VOICESTUDIO_BASE_URL": "http://[::1]:4000/v1",
                                     "VOICESTUDIO_API_KEY": "voice-secret"}, clear=True):
            self.render()
            self.assertEqual(self.connect.call_args.args[0], ("::1", 4000))
            os.environ["AG_MEDIA_TTS_BASE_URL"] = "http://127.0.0.1:5000/v1"
            self.render()
            self.assertEqual(self.connect.call_args.args[0], ("127.0.0.1", 5000))
        self.assertIn(b"Bearer voice-secret", first.request)
        self.assertNotIn(b"voice-secret", second.request)

    def test_local_speech_request_and_response(self):
        """Send just the expected model inputs and preserve sample rate and bytes."""
        audio = sample_wav()
        sock = FakeSocket(audio)
        self.connect.return_value = sock
        self.assertEqual(self.render(seed=0), self.output)
        self.assertEqual(self.connect.call_args.args[0], ("127.0.0.1", 3900))
        headers, body = sock.request.split(b"\r\n\r\n", 1)
        self.assertIn(b"POST /v1/audio/speech ", headers)
        self.assertIn(b"Authorization: Bearer fixture", headers)
        self.assertEqual(json.loads(body), {"model": "tts-1", "voice": "local-id", "input": "Привет!",
                                            "response_format": "wav", "language": "ru", "instruct": "calm", "seed": 0})
        self.assertEqual(self.output.read_bytes(), audio)

    def test_manual_ids_without_optional_catalog(self):
        """OpenAI-compatible servers may reject language extensions and list no voices."""
        sock = FakeSocket(sample_wav())
        self.connect.side_effect = [FakeSocket(b"", 404), FakeSocket(b"invalid"), FakeSocket(b"[]"), sock]
        with patch.dict(os.environ, AG_MEDIA_TTS_PROTOCOL="openai", AG_MEDIA_TTS_API_KEY=""):
            self.assertEqual(tts.discover(), {"models": [], "voices": []})
            self.render(seed=42)
        self.assertNotIn(b"language", sock.request)
        self.assertNotIn(b"seed", sock.request)
        self.assertIn(b'"instructions": "calm"', sock.request)
        self.assertNotIn(b"Authorization", sock.request)

    def test_file_paths_and_remote_voices_are_rejected(self):
        """Only provider IDs may reach the voice field."""
        for voice in ("https://outside/clip.wav", "/tmp/input.wav", "../input.wav", r"C:\input.wav"):
            with self.subTest(voice=voice), self.assertRaises(tts.ExternalTTSError):
                tts.synthesize("text", self.output, model="tts-1", voice=voice, language="en")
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
