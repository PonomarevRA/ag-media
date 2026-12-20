"""Verify portable UI choices through owned loopback ports, with no speech database."""

from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from voice_studio.app import interface_language
from voice_studio.app.server import Handler, StudioServer
from voice_studio.app.ui_bridge_gateway import create_gateway


def pack(code="de"):
    """Return a small data-only pack with a non-ASCII source key."""
    return {"locale": code, "name": "Deutsch", "messages": {"Настройки": "Einstellungen"}}


class LanguageTests(unittest.TestCase):
    """Use an empty workspace without touching real settings or model directories."""

    def setUp(self):
        """Store preferences in a new empty directory per test."""
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def serve(self, gateway=None):
        """Start a disposable Studio or forwarding gateway and return its actual port."""
        if gateway is None:
            server = StudioServer(("127.0.0.1", 0), Handler)
            server.studio = SimpleNamespace(root=self.root)
        else:
            server = create_gateway(0, gateway)
        thread = Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server.server_port

    def request(self, port, action=None, *, status=200, headers=None):
        """Use deliberately invalid speech parameters to prove presentation independence."""
        route = "/api/interface-language?lang=unsupported&speech_lang=invalid"
        client = HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            if action is None:
                client.request("GET", route)
            else:
                expected = {"Origin": f"http://127.0.0.1:{port}", "X-Voice-Studio": "1",
                            "Content-Type": "application/json"}
                raw = action if isinstance(action, bytes) else json.dumps(action).encode()
                client.request("POST", route, raw, expected if headers is None else headers)
            response = client.getresponse()
            self.assertEqual(response.status, status)
            self.assertEqual(response.getheader("Cache-Control"), "no-store")
            self.assertIn("application/json", response.getheader("Content-Type"))
            return json.loads(response.read())
        finally:
            client.close()

    def test_port_and_gateway_switch_preserve_ui_only(self):
        """Replace one pack through a separate origin while keeping the active preference."""
        first = self.serve()
        self.assertEqual(self.request(first), {"locale": None, "packs": []})
        self.assertFalse(list(self.root.iterdir()))
        self.request(first, {"locale": "en"})
        self.assertEqual(self.request(first, {"install": pack()})["locale"], "en")
        self.request(first, {"locale": "de"})
        second = self.serve()
        self.assertNotEqual(first, second)
        self.assertEqual(self.request(second), {"locale": "de", "packs": [pack()]})
        gateway = self.serve(gateway=second)
        revised = {**pack(), "name": "Deutsch neu"}
        self.request(gateway, {"install": pack("zh-Hant-TW")})
        self.request(gateway, {"install": revised})
        self.assertEqual(self.request(gateway), {"locale": "de", "packs": [revised, pack("zh-Hant-TW")]})
        self.assertEqual(self.request(first, {"remove": "de"}), {"locale": None, "packs": [pack("zh-Hant-TW")]})
        self.request(first, {"locale": "ru"})
        self.assertIsNone(self.request(second, {"locale": None})["locale"])
        self.assertEqual(list(self.root.iterdir()), [self.root / "interface-language.json"])

    def test_rejected_posts_do_not_modify_preferences(self):
        """Require local writes and a single known action, rejecting duplicate JSON keys."""
        port = self.serve()
        saved = self.request(port, {"locale": "en"})
        marker = {"Origin": f"http://127.0.0.1:{port}", "X-Voice-Studio": "1"}
        for headers in ({}, {"Origin": marker["Origin"]}, {**marker, "Origin": "https://example.invalid"}):
            self.request(port, {"locale": "ru"}, headers=headers, status=403)
        self.request(port, {"locale": "ru"}, headers=marker, status=415)
        for action in ({"locale": []}, {"locale": "de"}, {"remove": "ru"}, {"locale": "ru", "packs": []},
                       {"install": pack("en")}, b'{"locale":"ru","locale":"en"}', b'{"locale":"\\ud800"}'):
            self.request(port, action, status=400)
        self.assertEqual(self.request(port), saved)

    def change(self, action):
        """Send compact JSON through the same validation as a loopback request."""
        return interface_language.update(self.root, json.dumps(action, ensure_ascii=False).encode())

    def test_pack_boundaries(self):
        """Reject invalid codes, oversized input and unsafe keys before writing state."""
        for code in ("ru", "en", "EN", "de-de", "DE", "zh-hant", "en_US", "de/../", "a", "abcd"):
            with self.subTest(code=code), self.assertRaises(ValueError):
                self.change({"install": pack(code)})
        for extra in ({"name": " "}, {"name": "x" * 61}, {"name": "de\u202e"}, {"name": "de\n"},
                      {"script": "ignored"}, {"messages": {}}, {"messages": {"{0} {0}": "{0}"}},
                      {"messages": {str(i): "x" for i in range(6001)}},
                      {"messages": {str(i): "x" * 2000 for i in range(525)}}):
            with self.assertRaises(ValueError):
                self.change({"install": {**pack(), **extra}})
        for key, value in [("constructor", "a"), ("__proto__", "a"), ("prototype", "x"), ("", "x"),
                           ("k", 1), ("k", " "), ("k" * 1001, "v"), ("k", "v" * 2001)]:
            with self.assertRaises(ValueError):
                self.change({"install": {**pack(), "messages": {key: value}}})
        self.assertFalse(list(self.root.iterdir()))
        self.change({"install": pack("es-419")})
        self.assertEqual(self.change({"locale": "es-419"})["locale"], "es-419")

    def test_invalid_saved_state_is_never_republished(self):
        """Preserve malformed state instead of silently dropping existing translations."""
        path = self.root / "interface-language.json"
        path.write_bytes(b'{"locale":"fr","packs":[]}')
        with self.assertRaises(ValueError):
            self.change({"locale": "en"})
        self.assertEqual(path.read_bytes(), b'{"locale":"fr","packs":[]}')

    def test_concurrent_updates_and_failed_write(self):
        """Avoid lost updates under concurrent requests and preserve the old file on failure."""
        codes = ["de", "es", "fr", "it", "nl", "zh", "cs", "pt", "pl", "ko"]
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(self.change, [{"install": pack(code)} for code in codes]))
        state = self.change({"install": pack("fr")})
        self.assertCountEqual([item["locale"] for item in state["packs"]], codes)
        with self.assertRaises(ValueError):
            self.change({"install": pack("ja")})
        with patch.object(Path, "replace", side_effect=OSError("disk full")), self.assertRaises(OSError):
            self.change({"remove": "de"})
        self.assertEqual(interface_language.read(self.root), state)
        self.assertEqual(list(self.root.iterdir()), [self.root / "interface-language.json"])
