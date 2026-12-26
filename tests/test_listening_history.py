"""Exercise the listening API through real loopback requests in disposable workspaces."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from http.client import HTTPConnection
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest import TestCase
from unittest.mock import patch
from uuid import uuid4
import wave

from voice_studio.app import listening
from voice_studio.app.server import Handler, StudioServer
from voice_studio.app.studio import Studio


HISTORY = "/api/listening-history?lang=ru"
METRICS = "/api/listening-metrics?lang=ru&id="


class ListeningTests(TestCase):
    """Keep all recordings, synthesized files and SQLite state inside the test folder."""

    def setUp(self):
        """
        Start a local Studio with two different engines and no tracking service.
        """
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("voice_studio.app.studio.Tracking"))
        self.enterContext(patch.object(Handler, "log_message"))
        self.serve()
        self.first = self.take()
        self.second = self.take(model="external")
        self.group = {"ids": [self.first, self.second], "kind": "trial", "winner": self.second,
                      "matched": True, "position": 0.125}

    def serve(self, demo=False):
        """
        Reopen the same workspace on a fresh port with the requested demo scope.
        """
        self.studio = Studio(self.root, demo=demo)
        self.addCleanup(self.studio.worker.shutdown)
        server = StudioServer(("127.0.0.1", 0), Handler)
        server.studio = self.studio
        self.port = server.server_port
        worker = Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        worker.start()
        self.addCleanup(worker.join, 2)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

    def take(self, *, language="ru", model="qwen", kind="synthesis", status="done", demo=False, archived=False):
        """
        Produce a quarter-second PCM file and register it with the selected database flags.
        """
        key = uuid4().hex
        if kind == "recording":
            self.studio.write("INSERT INTO recordings(id,language,archived) VALUES(?,?,?)", (key, language, archived))
        else:
            self.studio.write("""INSERT INTO jobs(id,kind,model,status,language,demo,archived,text,seconds)
                                 VALUES(?,?,?,?,?,?,?,'Private script',0.25)""",
                              (key, kind, model, status, language, demo, archived))
        with wave.open(str(self.wav(key)), "wb") as output:
            output.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
            output.writeframes(b"\x00\x40" * 2000)
        return key

    def wav(self, key):
        """Locate a local fixture by its media ID."""
        return self.studio.media / f"{key}.wav"

    def request(self, path=HISTORY, data=None, *, status=200, headers=None):
        """
        Issue a GET or tagged JSON POST to the current port and check the transport contract.
        """
        client = HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            if data is None:
                client.request("GET", path)
            else:
                allowed = {"Origin": f"http://127.0.0.1:{self.port}", "X-Voice-Studio": "1",
                           "Content-Type": "application/json"}
                body = data if isinstance(data, bytes) else json.dumps(data).encode()
                client.request("POST", path, body, allowed if headers is None else headers)
            response = client.getresponse()
            result = json.loads(response.read())
            self.assertEqual(response.status, status, result)
            self.assertEqual(response.getheader("Cache-Control"), "no-store")
            return result
        finally:
            client.close()

    def test_waveform_and_level_of_visible_recordings_and_jobs(self):
        """
        Check actual metrics for a job and a source recording, including malformed audio.
        """
        source = self.take(kind="recording")
        for key in (self.first, source):
            result = self.request(METRICS + key)
            self.assertEqual(set(result), {"duration", "peaks", "peak", "levelDb", "method"})
            self.assertEqual((result["duration"], result["peak"]), (0.25, 0.5))
            self.assertTrue(result["peaks"])
            self.assertAlmostEqual(result["levelDb"], -6.0206, places=4)
        self.wav(source).write_bytes(b"broken")
        error = self.request(METRICS + source, status=422)
        self.assertNotIn(str(self.root), error["error"])
        self.assertEqual(self.request(METRICS + self.first)["peak"], 0.5)
        self.assertEqual(self.request(), {"items": []})

    def test_ineligible_takes_are_never_analyzed_or_saved(self):
        """
        Reject unknown, hidden and unsafe sources even when the file itself exists.
        """
        missing = self.take()
        self.wav(missing).unlink()
        linked = self.take()
        self.wav(linked).unlink()
        self.wav(linked).symlink_to(self.wav(self.first))
        hidden = ["../outside", uuid4().hex, missing, linked, self.take(demo=True), self.take(archived=True),
                  self.take(status="running"), self.take(status="failed"), self.take(kind="training"),
                  self.take(language="en"), self.take(kind="recording", language="en"),
                  self.take(kind="recording", archived=True)]
        with patch("voice_studio.audio.listening_metrics.analyze_wav") as analyze:
            for key in hidden:
                with self.subTest(key=key):
                    self.request(METRICS + key, status=404)
                    self.request(data={**self.group, "ids": [key, self.second]}, status=400)
            analyze.assert_not_called()
        self.request(data={**self.group, "ids": [self.take(kind="recording"), self.second]}, status=400)
        self.assertEqual(self.request(), {"items": []})

    def test_reopen_reshuffle_and_remove_preserve_audio(self):
        """
        Keep the vote across autosaves, shuffle and new server ports, then remove only the entry.
        """
        original = self.wav(self.first).read_bytes()
        saved = self.request(data=self.group)
        item, = saved["items"]
        self.assertEqual(set(item), set(self.group) | {"createdAt", "id"})
        self.assertRegex(item["id"], "^[a-f0-9]{32}$")
        self.assertTrue(item["createdAt"].endswith("Z"))
        self.assertIsNotNone(datetime.fromisoformat(item["createdAt"]))
        self.assertEqual({key: item[key] for key in self.group}, self.group)
        self.assertIs(item["matched"], True)
        previous = self.port
        self.serve()
        self.assertNotEqual(self.port, previous)
        self.assertEqual(self.request(), saved)
        revised = {**self.group, "ids": [self.second, self.first], "winner": None, "position": 0.2, "matched": False}
        latest, = self.request(data=revised)["items"]
        self.assertEqual((latest["id"], latest["winner"]), (item["id"], self.second))
        self.assertEqual(latest["ids"], revised["ids"])
        self.assertEqual(latest["position"], 0.2)
        self.assertIs(latest["matched"], False)
        self.assertEqual(self.request(data={"remove": item["id"]}), {"items": []})
        self.assertEqual(self.request(), {"items": []})
        self.assertEqual(self.wav(self.first).read_bytes(), original)
        self.assertTrue(self.wav(self.second).is_file())

    def test_history_scopes_and_library_changes(self):
        """
        Keep language, demo mode and round kinds separate and never replay an incomplete group.
        """
        first = self.request(data=self.group)["items"][0]
        other = {**self.group, "kind": "audition", "winner": "all"}
        self.request(data=other)
        self.request(data={**other, "winner": "none"})
        saved = self.request()
        self.assertEqual([row["winner"] for row in saved["items"]], ["none", self.second])
        english = "/api/listening-history?lang=en"
        self.assertEqual(self.request(english, {"remove": first["id"]}), {"items": []})
        self.request(english, self.group, status=400)
        self.assertEqual(self.request(), saved)
        self.serve(demo=True)
        self.assertEqual(self.request(data={"remove": first["id"]}), {"items": []})
        self.request(data=self.group, status=400)
        self.serve()
        self.assertEqual(self.request(), saved)
        self.studio.write("UPDATE jobs SET archived=1 WHERE id=?", (self.first,))
        self.assertEqual(self.request(), {"items": []})
        self.studio.write("UPDATE jobs SET archived=0 WHERE id=?", (self.first,))
        self.assertEqual(self.request(), saved)
        self.studio.delete("ru", "result", self.second)
        self.assertEqual(self.request(), {"items": []})
        self.request(data=self.group, status=400)

    def test_bad_writes_leave_saved_history_untouched(self):
        """
        Reject malformed, oversized, unauthorized and unrecognized metadata without mutation.
        """
        saved = self.request(data=self.group)
        self.request(data=self.group, headers={}, status=403)
        self.request(data=self.group, headers={"Origin": f"http://127.0.0.1:{self.port}",
                                              "X-Voice-Studio": "1", "Content-Type": "text/plain"}, status=415)
        self.request(data=b"[" * 4097, status=400)
        self.request(data=b"null", status=400)
        self.request(data=b"{", status=400)
        self.request("/api/listening-history?lang=fr", status=400)
        for change in ({"kind": "other"}, {"ids": [self.first]}, {"ids": [self.first] * 2},
                       {"ids": [self.first] * 17}, {"winner": uuid4().hex}, {"winner": False},
                       {"position": -1}, {"position": True}, {"position": float("inf")},
                       {"position": float("nan")}, {"matched": 1}, {"text": "Private script"},
                       {"remove": saved["items"][0]["id"]}):
            with self.subTest(change=change):
                self.request(data={**self.group, **change}, status=400)
        self.assertEqual(self.request(), saved)

    def test_concurrent_vote_and_autosaves(self):
        """
        Saving position in another tab cannot overwrite a simultaneous explicit vote.
        """
        auto = {**self.group, "kind": "comparison", "winner": None}
        vote = {**auto, "winner": self.first}
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(self.request, [HISTORY] * 4, [auto, vote, auto, auto]))
        latest, = self.request()["items"]
        self.assertEqual(latest["winner"], self.first)

    def test_bounded_history_is_newest_first_per_language(self):
        """
        Keep a full 16-model round and trim only older groups from the same language.
        """
        english = "/api/listening-history?lang=en"
        pair = [self.take(language="en"), self.take(language="en")]
        saved = self.request(english, {**self.group, "ids": pair, "winner": None})
        keys = [self.take() for _ in range(30)]
        for key in keys:
            listening.update_history(self.studio, "ru", json.dumps({**self.group, "ids": [key, self.second]}))
        full = {**self.group, "ids": keys[:16], "winner": None, "kind": "full"}
        groups = self.request(data=full)["items"]
        self.assertEqual(len(groups), 30)
        self.assertEqual(groups[0]["ids"], keys[:16])
        self.assertEqual([group["ids"][0] for group in groups[1:]], keys[:0:-1])
        rows = self.studio.rows("SELECT * FROM listening_history")
        self.assertEqual(len(rows), 31)
        self.assertNotIn("Private script", json.dumps(rows))
        self.assertEqual(self.request(english), saved)
