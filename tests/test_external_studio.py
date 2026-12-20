"""Exercise the local companion through MCP, Studio HTTP, the queue and final PCM."""

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch
import wave

from voice_studio.app.server import Handler, StudioServer
from voice_studio.app.studio import Studio
from voice_studio.mcp.voice_mcp import StudioClient, build_server


def quiet_wav():
    """Use a quiet alternating waveform surrounded by half a second of silence."""
    data = BytesIO()
    with wave.open(data, "wb") as stream:
        stream.setparams((1, 2, 24000, 0, "NONE", ""))
        silence = bytes(24000)
        stream.writeframes(silence + (b"\xf4\x01" * 50 + b"\x0c\xfe" * 50) * 240 + silence)
    return data.getvalue()


class Companion(BaseHTTPRequestHandler):
    """Serve just the documented catalog and speech endpoints on an ephemeral port."""

    def do_GET(self):
        """Return one engine and one saved profile."""
        self.server.calls.append((self.path, None))
        self.send_response(200)
        self.end_headers()
        data = [{"id": "demo-engine"}] if self.path == "/v1/models" else [{"voice_id": "saved"}]
        self.wfile.write(json.dumps({"data": data}).encode())

    def do_POST(self):
        """Record the exact JSON boundary and return the test waveform."""
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls.append((self.path, body))
        self.send_response(200)
        self.end_headers()
        self.wfile.write(self.server.audio)


@contextmanager
def serve(server):
    """Keep HTTP threads confined to one test and join before cleanup."""
    with server:
        thread = Thread(target=server.serve_forever, args=(.02,), daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


class ExternalStudioTests(IsolatedAsyncioTestCase):
    """Keep the real transport and worker but use synthetic audio and isolated storage."""

    def setUp(self):
        """Keep all network calls on a disposable companion, never on a user's server."""
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.provider = self.enterContext(serve(HTTPServer(("127.0.0.1", 0), Companion)))
        self.provider.calls = []
        self.provider.audio = quiet_wav()
        self.enterContext(patch.dict(os.environ, {
            "AG_MEDIA_TTS_BASE_URL": f"http://127.0.0.1:{self.provider.server_port}/v1",
            "AG_MEDIA_TTS_API_KEY": "test", "NO_PROXY": "127.0.0.1",
        }))
        self.enterContext(patch("voice_studio.app.studio.Tracking"))
        self.studio = Studio(self.root)
        self.studio.tracking.start.return_value = "test-run"
        self.addCleanup(self.studio.worker.shutdown)
        self.enterContext(patch("voice_studio.app.studio.availability", return_value={"qwen": {"ready": True}}))
        self.options = {"model": "demo-engine", "voice": "saved", "instructions": "soft"}
        self.request = {"text": "Прошло 5 минут.", "models": ["external"], "externalTts": self.options}

    async def test_real_mcp_to_companion_and_back(self):
        """Verify explicit discovery, Russian number expansion, quality metadata and WAV download."""
        server = self.enterContext(serve(StudioServer(("127.0.0.1", 0), Handler)))
        server.studio = self.studio
        client = StudioClient(server.server_port, self.root / "downloads")
        mcp = build_server(client, studio_root=self.root, graph_root=self.root / "graphs")

        async def call(name, **args):
            """Read structured output from the installed MCP SDK."""
            result = await mcp.call_tool(name, args)
            return result[1] if isinstance(result, tuple) else json.loads(result[0].text)

        state = self.studio.state("ru")
        self.assertFalse(state["engines"]["external"]["automatic"])
        self.assertEqual(self.provider.calls, [])
        catalog = await call("speech_external_catalog")
        self.assertEqual(catalog["voices"][0]["id"], "saved")
        jobs = await call("speech_generate", text=self.request["text"], engine="external",
                          external_model="demo-engine", external_voice="saved", instructions="soft", external_speed=1.1)
        self.studio.worker.shutdown()
        job = await call("speech_job", job_id=jobs["ids"][0], download=True)
        self.assertEqual(job["status"], "done", job)
        self.assertEqual(job["actualProvider"], "external")
        self.assertEqual(job["externalTts"], {"model": "demo-engine", "voice": "saved", "speed": 1.1})
        self.assertEqual(job["externalQuality"]["gainDb"], 6)
        self.assertEqual(job["externalQuality"]["trimStartMs"], 380)
        with wave.open(job["wavPath"]) as take:
            self.assertEqual(take.getparams()[:3], (1, 2, 24000))
        self.assertEqual([path for path, _ in self.provider.calls], ["/v1/models", "/v1/voices", "/v1/audio/speech"])
        body = self.provider.calls[-1][1]
        self.assertEqual(body["input"], "Прошло пять минут.")
        self.assertEqual(body["instructions"], "soft")
        self.assertEqual(body["speed"], 1.1)
        self.assertEqual(set(body), {"input", "voice", "model", "instructions", "response_format", "speed"})

    async def test_pronunciation_round_trip(self):
        """Preview is local. The UI, MCP, synthesis, recognition and history agree on the spoken script."""
        server = self.enterContext(serve(StudioServer(("127.0.0.1", 0), Handler)))
        server.studio = self.studio
        client = StudioClient(server.server_port, self.root / "downloads")
        mcp = build_server(client, studio_root=self.root, graph_root=self.root / "graphs")
        text = "Серж ждёт 5 минут."
        rules = [{"from": "Серж", "to": "Сёрдж"}]
        data = {"text": text, "pronunciation": rules}
        preview = client.request("pronunciation-preview", "ru", data)
        result = await mcp.call_tool("speech_pronunciation_preview", data)
        self.assertEqual(result[1] if isinstance(result, tuple) else json.loads(result[0].text), preview)
        self.assertEqual(preview, {"spokenText": "Сёрдж ждёт пять минут.", "matches": 1})
        self.assertFalse(self.provider.calls)
        result = await mcp.call_tool("speech_generate", {**data, "engine": "external",
                                                         "external_model": "demo-engine", "external_voice": "saved"})
        self.studio.worker.shutdown()
        job_id = (result[1] if isinstance(result, tuple) else json.loads(result[0].text))["ids"][0]
        job = client.request("voice-job", "ru", id=job_id)
        self.assertEqual(job["status"], "done")
        self.assertEqual(job["spokenText"], preview["spokenText"])
        self.assertEqual(self.provider.calls[0][1]["input"], preview["spokenText"])
        self.assertEqual(self.studio.state("ru")["jobs"][0]["text"], text)
        with patch.object(self.studio, "cached_word_graph", return_value={}) as graph:
            self.studio.inspect_words("ru", job_id)
            graph.assert_called_once_with("ru", job_id, preview["spokenText"])

    def test_pronunciation_controls_both_engines_and_scores(self):
        """Preserve the reference transcript and score each model against the actual reading."""
        rules = [{"from": "Прошло", "to": "Минуло"}]
        original = self.studio.record("ru", self.request["text"], quiet_wav())
        local_inputs = []

        def capture_local(model, job, demo):
            """Record the exact local engine input and return an ordinary waveform."""
            local_inputs.append((job["text"], job["verbatimText"]))
            Path(job["output"]).write_bytes(quiet_wav())

        request = {**self.request, "models": ["qwen", "external"], "pronunciation": rules,
                   "comparison": original, "refs": [original]}
        with patch("voice_studio.app.studio.generate", side_effect=capture_local), \
                patch("voice_studio.app.studio.measure", return_value={}) as measure:
            keys = self.studio.synthesize("ru", request)
            self.studio.worker.shutdown()
        expected = "Минуло пять минут."
        self.assertEqual(local_inputs, [(expected, True)])
        self.assertEqual([call.args[2] for call in measure.call_args_list], [expected, expected])
        self.assertEqual(self.provider.calls[0][1]["input"], expected)
        for key in keys:
            job = self.studio.synthesis_result("ru", key)
            self.assertEqual(job["text"], self.request["text"])
            self.assertEqual(job["spoken_text"], expected)

    def test_comparison_keeps_local_references_private(self):
        """Separate conditioning, scores and linked variants within the same batch."""
        original = self.studio.record("ru", "Контроль.", quiet_wav())

        def render_local(model, job, demo):
            """Ensure the local voice still gets its own references."""
            self.assertEqual(model, "qwen")
            self.assertEqual(job["references"][0]["text"], "Контроль.")
            Path(job["output"]).write_bytes(quiet_wav())

        with patch("voice_studio.app.studio.generate", side_effect=render_local):
            ids = self.studio.synthesize("ru", {**self.request, "models": ["external", "qwen"],
                                                "refs": [original], "prosody": {"tone": "question"}})
            self.studio.worker.shutdown()
        self.assertEqual(len(ids), 3)
        baseline, tone, native = [self.studio.synthesis_result("ru", key) for key in ids]
        self.assertEqual(tone["baseline_id"], baseline["id"])
        self.assertEqual(json.loads(native["refs"]), [original])
        self.assertIsNone(native["external_tts"])
        self.assertEqual(baseline["refs"], "[]")
        self.assertEqual([body["input"] for _, body in self.provider.calls],
                         ["Прошло пять минут.", "Прошло пять минут?"])
        self.assertNotIn(original, json.dumps(self.provider.calls))

    def test_default_studio_has_no_http_engine(self):
        """Local synthesis remains available without an HTTP server."""
        with patch.dict(os.environ, AG_MEDIA_TTS_BASE_URL=""):
            state = self.studio.state("ru")
            self.assertIn("qwen", state["engines"])
            self.assertNotIn("external", state["engines"])
            self.assertNotIn("external", state["modelNames"])
            with self.assertRaises(ValueError):
                self.studio.external_catalog()
            with self.assertRaises(ValueError):
                self.studio.synthesize("ru", self.request)
        self.assertFalse(self.provider.calls)

    def test_no_implicit_external_access(self):
        """Reject ambiguous choices, URLs and demo jobs before contacting the companion."""
        for overrides in ({"externalTts": None}, {"externalTts": {**self.options, "url": "http://example.org"}},
                          {"refs": ["local"]}, {"models": ["qwen"]}, {"checkpoints": {"external": "local"}}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                self.studio.synthesize("ru", {**self.request, **overrides})
        self.studio.demo = True
        with self.assertRaises(ValueError):
            self.studio.synthesize("ru", self.request)
        with self.assertRaises(ValueError):
            self.studio.external_catalog()
        self.assertFalse(self.provider.calls)

    def test_repeated_takes_preserve_scores(self):
        """Each independent take is scored without inventing a provider seed."""
        original = self.studio.record("ru", self.request["text"], quiet_wav())
        with patch("voice_studio.app.studio.measure", return_value={"whisper_word_error_rate": 0.1}):
            ids = self.studio.synthesize("ru", {**self.request, "comparison": original, "repeats": 3})
            self.studio.worker.shutdown()
        jobs = [self.studio.synthesis_result("ru", key) for key in ids]
        self.assertNotIn("seed", self.provider.calls[0][1])
        self.assertEqual(len(jobs), 3)
        self.assertTrue(all(record["seed"] is None for record in jobs))
        for job, (_, body) in zip(jobs, self.provider.calls):
            self.assertEqual(job["seed"], body.get("seed"))
            self.assertEqual(job["word_error_rate"], 0.1)

    def test_pauses_count_existing_silence_once(self):
        """A half second of silence on every edge must not become an extra second per join."""
        baseline, joined = self.studio.synthesize("ru", {**self.request, "text": "Первая. Вторая.",
                                                         "prosody": {"pauses": True}})
        self.studio.worker.shutdown()
        job = self.studio.synthesis_result("ru", joined)
        self.assertEqual(job["baseline_id"], baseline)
        # Two one-second segments, one 280 ms rest, outer margins of 120 and 180 ms.
        self.assertAlmostEqual(job["seconds"], 2.58, places=3)
        self.assertEqual([body["input"] for _, body in self.provider.calls],
                         ["Первая. Вторая.", "Первая.", "Вторая."])

    def test_generic_repeat_pairs_do_not_claim_native_seeds(self):
        """The baseline for each unseeded HTTP take belongs to the same requested round."""
        original = self.studio.record("ru", self.request["text"], quiet_wav())
        with patch("voice_studio.app.studio.measure", return_value={}):
            ids = self.studio.synthesize("ru", {**self.request, "comparison": original, "repeats": 2,
                                                "prosody": {"tone": "question"}})
            self.studio.worker.shutdown()
        jobs = [self.studio.synthesis_result("ru", key) for key in ids]
        self.assertEqual([job["baseline_id"] for job in jobs], [None, ids[0], None, ids[2]])
        self.assertTrue(all(job["seed"] is None for job in jobs))
        self.assertTrue(all("seed" not in body for _, body in self.provider.calls))

    def test_silence_fails_without_fallback(self):
        """A syntactically valid silent response must never appear as an approved take."""
        audio = bytearray(quiet_wav())
        audio[44:] = bytes(len(audio) - 44)
        self.provider.audio = audio
        key, = self.studio.synthesize("ru", self.request)
        self.studio.worker.shutdown()
        job = self.studio.state("ru")["jobs"][0]
        self.assertEqual(job["status"], "failed")
        self.assertIn("неслышимый", job["error"])
        self.assertFalse((self.studio.media / f"{key}.wav").exists())
