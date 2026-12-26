"""Check queue policy, passive status and isolation for the private SDK pilot."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import unittest
from unittest.mock import patch

from voice_studio import inference_queue as queue, service_pool

try:
    from ag_container import observed
except ImportError:
    observed = None


@unittest.skipUnless(os.name == "posix", "AGC1 needs Unix sockets")
class QueuePolicyTests(unittest.TestCase):
    """Keep normal installs independent of the SDK and preserve operator opt-outs."""

    def setUp(self):
        """Isolate the service catalog and never touch the host's active server."""
        self.root = Path(self.enterContext(TemporaryDirectory(dir="/tmp")))
        self.enterContext(patch.dict(os.environ, dict(AG_MEDIA_SERVICE_ROOT=str(self.root),
                               AG_MEDIA_PILOT="1", AG_MEDIA_OBSERVED_QUEUE="1"), clear=True))
        self.enterContext(patch.object(queue, "_tts", None))

    def test_legacy_and_disabled(self):
        """The master switch must fail closed without a matching private SDK."""
        with patch("voice_studio.core.container_sdk.sdk_root", return_value=None):
            queue.configure()
        self.assertFalse(queue.snapshot()["enabled"])
        self.assertFalse(service_pool.enabled("ocr"))
        self.assertNotIn("AG_MEDIA_RESIDENT_TTS", os.environ)
        self.assertFalse(any(self.root.iterdir()))

    @contextmanager
    def active(self, folder):
        """Hold the exact same server lifetime lock as the SDK."""
        import fcntl
        lock = folder / "server.lock"
        lock.touch(mode=0o600)
        with lock.open("rb") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            yield

    def test_invalid_snapshot(self):
        """Reject symlinks, arbitrary fields and malformed counter types."""
        folder = service_pool.directory("ocr", "test")
        foreign = self.root / "other"
        foreign.write_text("sensitive")
        target = folder / "queue.json"
        target.symlink_to(foreign)
        with self.active(folder):
            self.assertFalse(queue.snapshot()["lanes"]["ocr"]["epochs"])
            queue._publish(folder, {"queued": "sensitive", "workerId": "a" * 32})
            self.assertNotIn("sensitive", json.dumps(queue.snapshot()))
            self.assertEqual(foreign.read_text(), "sensitive")

    @unittest.skipUnless(observed, "Private observed SDK needed")
    def test_live_and_idle(self):
        """Polling must neither spawn a worker nor keep the old epoch alive."""
        folder = service_pool.directory("whisper", "test")
        with self.active(folder):
            jobs = observed.ObservedQueue(4, lambda data: queue._publish(folder, data))
            with jobs.slot(monotonic() + 1):
                status = queue.snapshot()["lanes"]["whisper"]
                self.assertEqual(status["running"], 1)
                self.assertEqual(status["active"][0]["state"], "running")
            self.assertEqual(queue.snapshot()["lanes"]["whisper"]["completed"], 1)
        self.assertFalse(queue.snapshot()["lanes"]["whisper"]["epochs"])

    @unittest.skipUnless(observed, "Private observed SDK needed")
    def test_synthesis_backpressure_and_opt_out(self):
        """Reject a ninth take and respect a disabled Vision service."""
        os.environ["AG_MEDIA_OCR_BATCH"] = "0"
        with patch("voice_studio.core.container_sdk.sdk_root", return_value=Path(observed.__file__).parents[1]):
            queue.configure()
        self.assertFalse(service_pool.enabled("ocr"))
        self.assertTrue(service_pool.enabled("whisper"))
        self.assertEqual(queue._tts.capacity, 8)
        queue._tts = observed.ObservedQueue(1)
        with queue.synthesis_slot(monotonic() + 1, None):
            self.assertEqual(queue.snapshot()["lanes"]["tts"]["running"], 1)
            with self.assertRaisesRegex(ValueError, "заполнена"), queue.synthesis_slot(monotonic() + 1, None):
                self.fail("Synthesis began without a free slot")
        lane = queue.snapshot()["lanes"]["tts"]
        self.assertEqual((lane["completed"], lane["rejected"]), (1, 1))
