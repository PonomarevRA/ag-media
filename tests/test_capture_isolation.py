"""Verify the boundary between the native service and its optional ML workers."""

from unittest import TestCase
from unittest.mock import patch

from voice_studio.app import capture_isolation as isolation


class CaptureIsolationTests(TestCase):
    """Cover alignment, fallback and restart without requiring any external model."""

    def test_reference_is_aligned_across_chunks_but_not_across_sessions(self):
        """A missing portion is zero-padded. A new recording must never reuse old audio."""
        cache = isolation.CaptureReference()
        cache.align("a", "system", 100, b"x" * 64)
        cache.align("a", "system", 102, b"y" * 64)
        self.assertEqual(cache.align("a", "microphone", 99, bytes(160)), bytes(32) + b"x"*64 + b"y"*64)
        self.assertIsNone(cache.align("a", "microphone", 104, bytes(32)))
        self.assertIsNone(cache.align("b", "microphone", 101, bytes(32)))

    def test_missing_model_still_filters_echo_reduced_input(self):
        """Only dialogue estimates skip strong filtering. Failures are visible to the client."""
        with patch.object(isolation._LANES["system"], "process_block") as worker, \
                patch.object(isolation, "_strong", return_value=b"ok") as strong:
            worker.return_value = b"ab", "unavailable"
            self.assertEqual(isolation.isolate_block(b"aa", lane="system"), (b"ok", "unavailable"))
            strong.assert_called_once_with(b"ab", microphone=False)
            worker.return_value = b"cd", "mrx"
            self.assertEqual(isolation.isolate_block(b"aa", lane="system"), (isolation._level_dialogue(b"cd"), "mrx"))
            strong.assert_called_once()

    def test_dialogue_gain_keeps_silence_and_limits_peaks(self):
        """Apply gain after MRX without modifying sample count or clipping PCM."""
        import struct

        pcm = struct.pack("<hhh", 0, 512, -128)
        self.assertEqual(struct.unpack("<hhh", isolation._level_dialogue(pcm)), (0, 1536, -384))
        pcm = struct.pack("<hhh", 0, -32768, 32767)
        self.assertEqual(struct.unpack("<hhh", isolation._level_dialogue(pcm)), (0, -27525, 27524))

    def test_mrx_microphone_level_preserves_quiet_speech_beside_peaks(self):
        """One peak must not reduce the gain on the remaining quiet samples."""
        import struct

        samples = (128,) * 16000 + (16000, 0)
        pcm = struct.pack("<16002h", *samples)
        output = struct.unpack("<16002h", isolation._level_dialogue(pcm, microphone=True))
        self.assertGreater(output[0], 1024)
        self.assertTrue(19660 < output[-2] <= 27525)
        self.assertEqual(output[-1], 0)

    def test_timeout_does_not_send_raw_audio_to_a_sink(self):
        """If the fallback also fails, signal failure rather than copying the input to the output."""
        lane = isolation._Lane()
        with patch.dict(isolation._LANES, {"microphone": lane}), \
                patch.object(lane, "_start", side_effect=TimeoutError), \
                patch.object(isolation, "_strong", side_effect=ValueError("filter failed")):
            with self.assertRaisesRegex(ValueError, "filter failed"):
                isolation.isolate_block(b"aa", lane="microphone")

    def test_private_worker_restarts_after_exit(self):
        """Exercise the actual socket framing, including a partial and a maximum block."""
        lane = isolation._Lane()
        self.addCleanup(lane.close)
        for size in (2, 192000):
            self.assertEqual(lane.process_block(bytes(size), None), (bytes(size), "strong"))
            self.assertIsNone(lane.process.poll())
            lane.process.kill()
            lane.process.wait()
