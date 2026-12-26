"""Verify file-backed GigaAM windowing without loading the optional model weights."""
from io import BytesIO, StringIO
import json
from unittest import TestCase, skipUnless
from unittest.mock import patch
import wave

try:
    from voice_studio.speech import gigaam_worker as worker
except ModuleNotFoundError as error:
    if error.name not in {"numpy", "onnxruntime"}:
        raise
    worker = None


@skipUnless(worker, "GigaAM runtime not installed")
class WorkerWindowTests(TestCase):
    """Exercise both CLI and resident input using the same PCM and fake decoder."""

    def recording(self, pcm):
        """Wrap a controlled 16 kHz mono signal in an in-memory WAV."""
        data = BytesIO()
        with wave.open(data, "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            wav.writeframes(pcm)
        data.seek(0)
        return data

    def test_pause_spanning_scan_boundary_and_context(self):
        """A silence across 18 s must still split at 17.5 s with 480 ms on either side."""
        tone = b"\0\x20" * 16000
        source = self.recording(tone * 16 + bytes(3 * 32000) + tone * 7)
        original = wave.Wave_read.readframes
        reads = []

        def limited_read(stream, count):
            """Observe actual read sizes including the silence scan."""
            reads.append(count)
            return original(stream, count)

        with patch.object(wave.Wave_read, "readframes", limited_read), patch.object(worker, "Decoder") as factory:
            decoder = factory.return_value
            decoder.decode.side_effect = [[("▁один", 1000)], [("▁два", 2500)]]
            result = worker.transcribe(source, None, None, None, "1", 1)
        self.assertLessEqual(max(reads), (18000 + 960) * 16)
        self.assertEqual([len(call.args[0]) for call in decoder.decode.call_args_list], [17980*16, 8980*16])
        self.assertEqual(result["transcription"], [
            {"text": "один", "offsets": {"from": 840, "to": 1040}},
            {"text": "два", "offsets": {"from": 19360, "to": 19560}},
        ])

    def test_resident_silence_and_partial_hop(self):
        """Skip silent windows and keep partial 10 ms hops in the final audio."""
        with patch.object(worker, "Decoder") as factory, patch("sys.stdout", new_callable=StringIO) as stdout:
            decoder = factory.return_value
            decoder.decode.return_value = [("▁да", 500)]
            request = json.dumps({"id": 7, "wav": "test.wav", "words": False})
            for pcm in (bytes(25 * 32000), b"\0\x20" * 16087):
                source = self.recording(pcm)
                with patch.object(worker.wave, "open", return_value=wave.open(source, "rb")):
                    worker.reply(decoder, request)
        first, second = map(json.loads, stdout.getvalue().splitlines())
        self.assertEqual(first["body"]["transcription"], [])
        self.assertEqual(second["body"]["transcription"][0]["text"], "да")
        self.assertEqual(len(decoder.decode.call_args.args[0]), 16080)
        decoder.decode.assert_called_once()

    def test_truncated_recording_is_not_a_successful_partial_transcript(self):
        """Reject an incomplete last sample block before publishing partial text."""
        source = self.recording(bytes(22 * 32000))
        source.truncate(len(source.getvalue()) - 2)
        with patch.object(worker, "Decoder"), self.assertRaises(ValueError):
            worker.transcribe(source, None, None, None, "0", 1)
