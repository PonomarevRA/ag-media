"""Exercise file windows without importing the optional F5 and PyTorch engines."""
import importlib.util
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


class WindowTests(unittest.TestCase):
    """Check the same CPU adapter against an instrumented tensor factory."""

    def setUp(self):
        """Use a private checkpoint and read exact ranges directly from its mappings."""
        self.path = Path(self.enterContext(TemporaryDirectory())) / "model.safetensors"
        self.start = 80
        self.path.write_bytes(bytes(self.start) + struct.pack("<fff", 1, 2, 3))

        def narrow(axis, offset, count):
            """Observe the exact slices without importing the native CPU backend."""
            values = struct.unpack_from(f"<{count}f", self.path.read_bytes(), offset * 4)
            return SimpleNamespace(reshape=lambda shape: (values, shape))

        self.load = Mock(return_value=SimpleNamespace(narrow=narrow))
        torch = SimpleNamespace(nn=SimpleNamespace(Module=object), from_file=self.load, float32="float")
        modules = {
            "accelerate": Mock(), "f5_tts.api": SimpleNamespace(F5TTS=object),
            "f5_tts.infer": Mock(), "f5_tts.model": SimpleNamespace(CFM=object, DiT=Mock()),
            "omegaconf": Mock(), "safetensors": Mock(), "torch": torch, "transformers": SimpleNamespace(),
        }
        spec = importlib.util.find_spec("voice_studio.synthesis.f5_windows")
        self.adapter = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, modules):
            spec.loader.exec_module(self.adapter)
        self.assertNotIn("pipeline", vars(modules["transformers"]))

    def block(self, size=8):
        """Offset order is deliberately different from the state dictionary order."""
        stamp = self.path.stat()
        keys = {"bias": ("b", (1,)), "weight": ("w", (1, 2))}
        spans = {"w": (size, "F32", self.start), "b": (4, "F32", self.start + 8)}
        return self.adapter.MappedBlock(None, self.path, stamp, keys, spans)

    @unittest.skipUnless(sys.byteorder == "little", "native F32 windows require little endian")
    def test_reuses_offsets_but_releases_each_window(self):
        """Repeated calls keep only metadata and never parse the checkpoint again."""
        block = self.block()
        states = [block._state(), block._state()]
        self.assertEqual(self.load.call_count, 2)
        self.load.assert_called_with(str(self.path), shared=False, size=23, dtype="float")
        for state in states:
            self.assertEqual(state, {"bias": ((3.,), (1,)), "weight": ((1., 2.), (1, 2))})
        self.adapter.safe_open.assert_not_called()

    def test_rejects_bad_range_or_replaced_checkpoint(self):
        """Abort before mapping bytes that no longer match the validated layout."""
        with self.assertRaisesRegex(ValueError, "storage"):
            self.block(size=4)
        block = self.block()
        replacement = self.path.with_suffix(".tmp")
        replacement.write_bytes(self.path.read_bytes())
        replacement.replace(self.path)
        with self.assertRaisesRegex(ValueError, "changed"):
            block._state()

    @unittest.skipUnless(sys.byteorder == "little", "native F32 windows require little endian")
    def test_catches_replacement_during_open(self):
        """Reject a different same-size checkpoint opened between the two checks."""
        block = self.block()
        replacement = self.path.with_suffix(".tmp")
        replacement.write_bytes(self.path.read_bytes())
        self.load.side_effect = lambda *args, **kwargs: replacement.replace(self.path)
        with self.assertRaisesRegex(ValueError, "changed"):
            block._state()

    def test_optional_asr_delegates_to_upstream_and_restores_imports(self):
        """Leave lazy Transformers exports untouched after successful and failed imports."""
        factory = Mock()
        package = SimpleNamespace()
        modules = {"transformers": package, "transformers.pipelines": SimpleNamespace(pipeline=factory),
                   "f5_tts.api": None}
        with patch.dict(sys.modules, modules):
            with self.assertRaises(ImportError):
                self.adapter._load_api()
            self.assertNotIn("pipeline", vars(package))
            self.assertIs(self.adapter._asr_pipeline("asr", device="cpu"), factory.return_value)
            factory.assert_called_once_with("asr", device="cpu")
            package.pipeline = factory
            with self.assertRaises(ImportError):
                self.adapter._load_api()
            self.assertIs(package.pipeline, factory)
