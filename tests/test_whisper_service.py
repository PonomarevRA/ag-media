"""Whisper Base queue contract, request separation, cancellation and Metal validation."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from voice_studio.speech import recognition, whisper_client as client, whisper_service as service
from voice_studio.core.analysis_cancel import AnalysisCancelled, analysis_cancellation


def payload(language="hi", words=1, threads=4, pcm=b"\0\0"):
    """One valid PCM sample, replaceable with malformed inputs in the wire tests."""
    return service.HEADER.pack(bytes(16), language.encode(), words, threads) + pcm


class WhisperBatchTests(TestCase):
    """Never use a draft or write to another upload's output on failure."""

    def setUp(self):
        """Isolate lease files and publication from the actual Studio workspace."""
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.job = (self.folder / "input.wav", self.folder / "result")
        self.result = {"transcription": [], "result": {"language": "hi"}}
        self.meta = dict(device="cpu", language="hi", threads=4, words=True, group=2, pid=1, call=1, decode_ms=9)

    def test_wire_bounds(self):
        """Reject unknown language, option combinations, invalid sample and thread counts."""
        for data in (b"bad", payload("xyz"), payload(words=2), payload(threads=0),
                     payload(threads=33), payload(pcm=b"x"), payload(pcm=b"")):
            with self.assertRaises(ValueError):
                service.unpack(data)
        self.assertEqual(service.unpack(payload("haw"))[1], "haw")

    def test_row_isolation(self):
        """A cancelled or malformed request cannot remove the other replies."""
        instance = service.Decoder.__new__(service.Decoder)
        instance.folder, instance.device, instance.count = self.folder, "cpu", 0
        instance.lib = Mock()
        instance.loaded, instance.model = False, b"model"
        instance.lib.ag_open.return_value = 0
        instance.lib.ag_decode.return_value = json.dumps(self.result).encode()
        self.assertIsNone(instance.one(payload(), 1))
        instance.lib.ag_decode.assert_not_called()
        (self.folder / bytes(16).hex()).touch()
        replies = instance.dispatch([(None, b"!"), (None, payload()), (None, payload())])
        self.assertIsNone(next(replies))
        instance.lib.ag_decode.assert_not_called()
        good = next(replies)
        self.assertEqual(instance.lib.ag_decode.call_count, 1)
        self.assertIsNotNone(next(replies))
        self.assertEqual(instance.lib.ag_decode.call_count, 2)
        instance.lib.ag_open.assert_called_once_with(b"model", False)
        meta, result = good.split(b"\n", 1)
        self.assertEqual(json.loads(meta)["group"], 3)
        self.assertEqual(json.loads(result), self.result)

    def test_invalid_language_keeps_original_output(self):
        """A broken worker must not publish even partly valid rows."""
        output = self.job[1].with_suffix(".json")
        output.write_bytes(b"existing")
        self.result["transcription"] = [{"text":"sample", "offsets":{"from":0, "to":1}}]
        self.result["result"]["language"] = "ar"
        with patch.object(client, "request", return_value=(self.meta, self.result)):
            self.assertIsNone(client.attempt(self.job, recognition.MODEL, "hi", ["-sow", "-ml", "1"],
                                             4, "cpu", monotonic()+10, 1))
        self.assertEqual(output.read_bytes(), b"existing")

    def test_invalid_or_empty_worker_reply(self):
        """Do not publish empty rows or a partial response lacking execution metadata."""
        for rows in ([], [{"text": "sample", "offsets": {"from": 0, "to": 1}}]):
            self.result["transcription"] = rows
            meta = self.meta.copy()
            if rows:
                del meta["pid"]
            with patch.object(client, "request", return_value=(meta, self.result)):
                self.assertIsNone(client.attempt(self.job, recognition.MODEL, "hi", ["-sow", "-ml", "1"],
                                                 4, "cpu", monotonic()+10, 1))
            self.assertFalse(self.job[1].with_suffix(".json").exists())

    def test_cancel_unlinks_lease(self):
        """Cancellation stops waiting and invalidates a queued native decode."""
        stop = Event()

        def cancel(*_):
            """Simulate a disconnect just after submission."""
            stop.set()
            return b"{}\n{}"

        with (patch.object(client.service_pool, "directory", return_value=self.folder),
              patch.object(client, "encode", return_value=payload()), patch.object(client, "exchange", cancel),
              analysis_cancellation(stop), self.assertRaises(AnalysisCancelled)):
            client.attempt(self.job, recognition.MODEL, "hi", [], 4, "cpu", monotonic()+3, 1)
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_metal_shadows_stock(self):
        """The stock transcript wins even when a valid Metal result differs."""
        with (patch.dict(os.environ, AG_MEDIA_WHISPER_BATCH="1", AG_MEDIA_WHISPER_DEVICE="metal"),
              patch.object(recognition, "ready", return_value=True),
              patch.object(recognition, "_resident_whisper", return_value={"transcription": [{"text":"draft"}]}),
              patch.object(recognition, "_stock_whisper", return_value=[self.result]),
              patch.object(recognition.inference_pilot, "event") as event):
            result = recognition.run_whisper.__wrapped__([self.job], "hi", [], recognition.MODEL, 4, 600, 30)
        self.assertEqual(result, [self.result])
        event.assert_called_once_with("whisper_batch_shadow", match=False, published="stock",
                                      language="hi", stock_rows=0, metal_rows=1, same_text=0, same_offsets=0)

    @skipUnless(os.name == "posix", "Requires Unix sockets")
    def test_unsupported_inputs_stay_on_cli(self):
        """Do not opt alternate models, auto-detection, live capture or recovery into the queue."""
        with (patch.dict(os.environ, AG_MEDIA_PILOT="1", AG_MEDIA_WHISPER_BATCH="1",
                         VOICE_WHISPER_CLI="", VOICE_WHISPER_MODEL=""),
              patch.object(client, "LIBRARY", Path(__file__))):
            base = client.whisper_base_model()
            self.assertTrue(client.eligible([self.job], "en", [], base, 4, 600, None))
            self.assertFalse(client.eligible([self.job], "auto", [], base, 4, 600, None))
            self.assertFalse(client.eligible([self.job], "en", ["-tr"], base, 4, 600, None))
            self.assertFalse(client.eligible([self.job], "en", [], base, 4, 90, None))
            self.assertFalse(client.eligible([self.job], "en", [], base, 4, 600, print))
            self.assertFalse(client.eligible([self.job], "en", [], self.folder / "other", 4, 600, None))
