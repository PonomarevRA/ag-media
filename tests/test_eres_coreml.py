"""Check Studio's opt-in encoder boundary without loading weights or native libraries."""

from array import array
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from voice_studio.core.inference_memory import embedding_mib
from voice_studio.speech import eres_coreml as eres
from voice_studio.speech import speaker_review as review


class GuardedEncoderTests(TestCase):
    """Exercise qualification, backend fallback and model scope independently of macOS."""

    def setUp(self):
        """Give each test a fresh worker and an observable native prediction."""
        self.native = object()
        self.encoder = eres.GuardedEncoder("unverified.onnx", 2, self.native)
        self.pcm = array("h", [0] * 16000)
        self.result = (1.,) + (0.,) * 511
        self.reference = Mock(return_value=self.result)
        events = patch.object(eres.pilot, "event")
        self.events = events.start()
        self.addCleanup(events.stop)

    def embed(self, rate=16000):
        """Use the original PCM object so fallback tests can verify its identity."""
        return self.encoder.embed(self.pcm, rate, False, self.reference)

    def test_gate_and_reservations(self):
        """Require both flags and raise the embedding worker's memory estimate together."""
        with patch.object(review, "native_embedding_extractor", return_value=self.native):
            for pilot, flag in (("0", "1"), ("1", "0"), ("1", "true"), ("1", "1")):
                with patch.dict(os.environ, AG_MEDIA_PILOT=pilot, AG_MEDIA_ERES_COREML=flag):
                    extractor = review.worker_extractor("model")
                    if pilot == flag == "1":
                        self.assertIsInstance(extractor, eres.GuardedEncoder)
                        self.assertEqual(embedding_mib(), 640)
                    else:
                        self.assertIs(extractor, self.native)
                        self.assertEqual(embedding_mib(), 250)

    def test_changed_model_cannot_open_session(self):
        """Keep an unverified source on Sherpa without opening the accelerator graph."""
        with patch.object(eres.pilot, "digest", return_value="changed"), patch.object(eres, "_session") as load:
            self.assertIs(self.embed(), self.result)
            self.assertEqual(self.encoder.disabled, "digest_mismatch")
            load.assert_not_called()
            self.reference.assert_called_once_with(self.native, self.pcm, 16000, False)

    def test_unsupported_window_does_not_disable_next_request(self):
        """Skip resampling or padding when a source falls outside the measured range."""
        with patch.object(self.encoder, "_qualify") as qualify:
            self.embed(8000)
            self.pcm = array("h", [1] * 100)
            self.embed()
            self.pcm = array("h", [1] * 65000)
            self.embed()
            qualify.assert_not_called()
        self.assertEqual(self.reference.call_count, 3)
        self.assertFalse(self.encoder.disabled)

    def test_failed_quality_reuses_first_native_result_and_disables_acceleration(self):
        """Avoid repeating either qualification or the first window after drift."""
        with patch.object(self.encoder, "_qualify", side_effect=eres.Rejected("reference_drift")) as check:
            self.assertIs(self.embed(), self.result)
            self.assertIs(self.embed(), self.result)
            check.assert_called_once()
        self.assertEqual(self.reference.call_count, 2)
        self.assertEqual(self.events.call_args.kwargs["status"], "fallback")

    def test_success_uses_only_accelerator_after_qualification(self):
        """Keep the fast path independent of baseline inference for later windows."""
        self.encoder.session = object()
        with patch.object(self.encoder, "_predict", return_value=self.result) as predict:
            self.assertIs(self.embed(), self.result)
            predict.assert_called_once_with(self.encoder.session, self.pcm, 100)
        self.reference.assert_not_called()
        self.assertEqual(self.events.call_args.kwargs["status"], "call")

    def test_hot_session_failure_falls_back_without_serializing_exceptions(self):
        """Discard a failed resident session without emitting sensitive diagnostics."""
        self.encoder.session = object()
        with patch.object(self.encoder, "_predict", side_effect=RuntimeError("/local/path")):
            self.assertIs(self.embed(), self.result)
        self.assertIsNone(self.encoder.session)
        self.assertEqual(self.events.call_args.kwargs["reason"], "RuntimeError")
        self.assertNotIn("/local/path", str(self.events.call_args))

    def test_frontend_reuse_does_not_keep_utterances(self):
        """Reuse a bounded number of shapes and make a new stream for every call."""
        try:
            import numpy
        except ImportError:
            self.skipTest("Studio optional speech runtime")
        self.encoder.root = Path("unused")
        sizes = [100, 100, 101, 102, 103, 104, 100]
        self.encoder.hashes = {f"features-{n}.onnx": "test" for n in sizes}
        with patch.object(eres, "_verified"), patch.object(review, "native_embedding_extractor") as factory:
            frontend = factory.return_value
            for n in sizes:
                frontend.compute.return_value = numpy.zeros(n * 80)
                output = self.encoder._features(self.pcm, n)
                self.assertEqual(output.shape, (1, n, 80))
                self.assertLessEqual(len(self.encoder.frontends), 4)
            self.assertEqual(factory.call_count, 6)
            self.assertEqual(frontend.create_stream.call_count, len(sizes))

    def test_provider_registration_is_insufficient(self):
        """Demand an executed kernel in the first prediction trace."""
        with TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.json"
            session = Mock()
            session.end_profiling.return_value = str(trace)
            trace.write_text(json.dumps([{"cat": "Node", "args": {"provider": "CPUExecutionProvider"}}]))
            with self.assertRaisesRegex(eres.Rejected, "provider_unobserved"):
                eres._observed(session)
            trace.write_text(json.dumps([{"cat": "Node", "args": {"provider": eres.PROVIDER}}]))
            self.assertEqual(eres._observed(session), 1)
