"""Contract tests for the screen recorder's music-aware speech worker."""

from importlib.util import find_spec
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from voice_studio.audio import capture_isolation as isolation


class CaptureIsolationTests(unittest.TestCase):
    """Cover native-free validation and bypasses in the base Studio interpreter."""

    def test_tagger_limits_cpu_parallelism(self):
        """Bound each Zipformer session even when two sources run concurrently."""
        sherpa = Mock()
        with patch.dict("sys.modules", {"sherpa_onnx": sherpa}), \
                patch.object(isolation, "MODEL", Mock()), patch.object(isolation, "LABELS", Mock()):
            isolation._load_tagger()
        options = sherpa.AudioTaggingModelConfig.call_args.kwargs
        self.assertEqual((options["num_threads"], options["provider"]), (2, "cpu"))

    def test_bad_boundaries_rejected_before_models(self):
        """Reject malformed PCM and misaligned references before entering any native code."""
        processor = isolation.VoiceIsolation()
        for pcm in (b"", b"x", b"xx" * 96_001):
            with self.assertRaises(ValueError):
                processor.process(pcm)
        with self.assertRaises(ValueError):
            processor.process(b"xx", b"xxxx")

    def test_silence_does_not_load_models(self):
        """Handle silent blocks of both supported endpoint lengths without loading the classifiers."""
        processor = isolation.VoiceIsolation()
        with patch.object(isolation, "_load_tagger") as load:
            for length in (1, 96_000):
                pcm = bytes(length * 2)
                self.assertEqual(processor.process(pcm), (pcm, "strong"))
            load.assert_not_called()

    def test_cancellation_precedes_music_and_does_not_change_sample_count(self):
        """Check the exact echo reference and reject accidental truncation."""
        processor = isolation.VoiceIsolation()
        pcm = b"xy" * 500
        system = b"ab" * 500
        cancel = Mock(return_value=bytes(len(pcm)))
        with patch.dict("sys.modules", {"voice_studio.audio.capture_echo": SimpleNamespace(cancel_echo=cancel)}):
            self.assertEqual(processor.process(pcm, system), (bytes(len(pcm)), "strong"))
            cancel.assert_called_once_with(pcm, system)
            cancel.return_value = b""
            self.assertEqual(processor.process(pcm, system), (pcm, "unavailable"))


@unittest.skipUnless(find_spec("numpy"), "Optional audio runtime required")
class CaptureMusicGateTests(unittest.TestCase):
    """Exercise routing without requiring installed weights or real recordings."""

    def setUp(self):
        import numpy as np

        self.np = np
        self.processor = isolation.VoiceIsolation()
        self.tagger = Mock()
        self.processor._tagger = self.tagger
        self.speech = SimpleNamespace(index=0, prob=.98)
        self.music = SimpleNamespace(index=137, prob=.75)
        self.pcm = b"\x00\x10" * 64_000

    def test_mixed_music_at_the_tail_is_found_even_if_speech_ranks_first(self):
        """Scan the final off-grid window and recognize music alongside higher scoring speech."""
        self.tagger.compute.side_effect = [[self.speech]] * 4 + [[self.speech, self.music]]
        self.processor._dialogue = lambda samples: samples
        self.assertEqual(self.processor.process(self.pcm), (self.pcm, "mrx"))
        self.assertEqual(self.tagger.compute.call_count, 5)

    def test_no_music_skips_separator_and_pads_a_short_tail(self):
        """Pass a padded tail only to the classifier, retaining the original PCM length."""
        self.tagger.compute.return_value = [self.speech, SimpleNamespace(index=137, prob=.12)]
        with patch.object(isolation, "_Dialogue") as create:
            self.assertEqual(self.processor.process(b"xy"), (b"xy", "strong"))
            create.assert_not_called()
        rate, samples = self.tagger.create_stream.return_value.accept_waveform.call_args.args
        self.assertEqual((rate, len(samples)), (16_000, 24_000))
        self.assertFalse(samples[1:].any())

    def test_models_are_cached_and_output_is_clamped(self):
        """Load each model once and saturate the output instead of wrapping loud samples."""
        self.tagger.compute.return_value = [self.music]
        processor = isolation.VoiceIsolation()
        result = self.np.array([2, -2, 0], dtype=self.np.float32)
        with patch.object(isolation, "_load_tagger", return_value=self.tagger) as load, \
                patch.object(isolation, "_Dialogue", return_value=lambda samples: result.copy()) as create:
            for _ in range(2):
                self.assertEqual(processor.process(b"ab" * 3), (b"\xff\x7f\x00\x80\0\0", "mrx"))
            load.assert_called_once()
            create.assert_called_once()

    def test_unavailable_model_keeps_valid_echo_cancellation(self):
        """Keep the echo-reduced source when a model cannot be loaded."""
        reduced = b"aa" * 64_000
        echo = SimpleNamespace(cancel_echo=lambda pcm, reference: reduced)
        self.tagger.compute.return_value = [self.music]
        with patch.dict("sys.modules", {"voice_studio.audio.capture_echo": echo}), \
                patch.object(isolation, "_Dialogue", side_effect=FileNotFoundError):
            self.assertEqual(self.processor.process(self.pcm, self.pcm), (reduced, "unavailable"))

    def test_bad_model_output_falls_back_to_input(self):
        """Guard against invalid lengths and nonfinite samples before PCM conversion."""
        self.tagger.compute.return_value = [self.music]
        for output in (self.np.full(64_000, self.np.nan), self.np.zeros(63_999)):
            self.processor._dialogue = Mock(return_value=output)
            self.assertEqual(self.processor.process(self.pcm), (self.pcm, "unavailable"))

    @unittest.skipUnless(find_spec("torch"), "Torch runtime required")
    def test_valid_metal_output_does_not_reload_cpu_weights(self):
        """Use the average of both dialogue channels and keep the Metal model resident."""
        import torch

        stereo = Mock(shape=(2, 32))
        separator = isolation._Dialogue.__new__(isolation._Dialogue)
        separator.device = "mps"
        channels = torch.stack([torch.zeros(32), torch.ones(32)])
        separator.model = Mock(return_value=channels.unsqueeze(0))
        separator._cpu_model = Mock()
        result = separator._separate(stereo)
        stereo.to.assert_called_once_with("mps")
        separator.model.assert_called_once_with(stereo.to.return_value)
        separator._cpu_model.assert_not_called()
        self.assertTrue(torch.equal(result, torch.full((32,), .5)))

    @unittest.skipUnless(find_spec("torch"), "Torch runtime required")
    def test_mrx_discards_only_non_dialogue_decoders_after_loading(self):
        """Require strict loading against the full network before pruning the private copy."""
        import torch

        model = isolation._Dialogue.__new__(isolation._Dialogue)
        model._dialogue_index = 1
        model._weights = "fixture.pth"
        network = torch.nn.Module()
        network._decoders = torch.nn.ModuleList([torch.nn.Linear(1, 1) for _ in range(3)])
        dialogue = network._decoders[1]
        model._factory = Mock(return_value=network)
        with patch.object(torch, "load", return_value=network.state_dict()):
            loaded = model._cpu_model()
        self.assertFalse(loaded.training)
        self.assertEqual(list(loaded._decoders), [dialogue])

    @unittest.skipUnless(find_spec("torch"), "Torch runtime required")
    def test_metal_retries_the_same_block_and_stays_on_cpu(self):
        """Recover from unsupported operations, invalid lengths and nonfinite GPU output."""
        import torch

        original = torch.ones(2, 32)
        stereo = Mock(shape=original.shape)
        stereo.to.return_value = original
        for failure in (RuntimeError("MPS unavailable"), torch.zeros(1, 2, 31),
                        torch.full((1, 2, 32), float("nan"))):
            separator = isolation._Dialogue.__new__(isolation._Dialogue)
            separator.device = "mps"
            gpu = Mock(side_effect=[failure])
            separator.model = gpu
            cpu = Mock(return_value=original.unsqueeze(0))
            separator._cpu_model = Mock(return_value=cpu)
            for _ in range(2):
                result = separator._separate(stereo)
                self.assertTrue(torch.equal(result, original[0]))
                self.assertIs(cpu.call_args.args[0], stereo)
            self.assertEqual(separator.device, "cpu")
            self.assertEqual(cpu.call_count, 2)
            separator._cpu_model.assert_called_once()
            gpu.assert_called_once()

    @unittest.skipUnless(find_spec("torch") and find_spec("torchaudio"), "TorchAudio runtime required")
    def test_mrx_uses_only_dialogue_and_restores_gain(self):
        """An identity dialogue estimate should survive normalization and the two resamplers."""
        import torch
        from torchaudio.transforms import Resample

        model = isolation._Dialogue.__new__(isolation._Dialogue)
        model.device = "cpu"
        model.to_model = Resample(16_000, 44_100)
        model.to_pcm = Resample(44_100, 16_000)
        model.model = Mock(side_effect=lambda audio: audio.unsqueeze(0))
        for frames in (1, 16_001, 96_000):
            samples = self.np.full(frames, .005, dtype=self.np.float32)
            output = model(samples)
            self.assertEqual(len(output), frames)
            stereo = model.model.call_args.args[0]
            self.assertEqual(stereo.size(0), 2)
            self.assertGreaterEqual(stereo.size(1), 8192)
            self.assertGreater(float(stereo.abs().max()), .08)
            if frames > 1:
                self.assertAlmostEqual(float(output[100:-100].mean()), .005, places=4)
