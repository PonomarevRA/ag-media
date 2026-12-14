"""Numerical smoke tests and failure isolation for exported ONNX precision variants."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from voice_paths import model_path
from voice_studio.core.optional_runtime import runtime_path
from voice_studio.graph_runtime.precision import convert


class PrecisionTests(unittest.TestCase):
    """Run real converters and real CPU kernels with a held-out sample."""

    @classmethod
    def setUpClass(cls):
        """Use the same optional packages and ABI as the calibration process."""
        root = Path(__file__).resolve().parents[1]
        paths = [root / "var/graphdeps", runtime_path("vision"), runtime_path("gigaam")]
        cls.enterClassContext(patch.object(sys, "path", list(map(str, paths)) + sys.path))
        try:
            import numpy as np
            import onnx
            import onnxruntime as ort
            from onnxruntime.quantization import quantize_static
            from onnxruntime.transformers.float16 import convert_float_to_float16
        except ImportError as exc:
            raise unittest.SkipTest(f"Graph optimization dependency missing: {exc}") from exc
        cls.np, cls.onnx, cls.ort = np, onnx, ort
        cls.options = ort.SessionOptions()
        cls.options.intra_op_num_threads = 1
        cls.options.log_severity_level = 3

    def setUp(self):
        """Create a small model with distinct filters and nontrivial calibration ranges."""
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = self.root / "source.onnx"
        self.target = self.root / "candidate.onnx"
        h = self.onnx.helper
        dtype = self.onnx.TensorProto.FLOAT
        x = h.make_tensor_value_info("x", dtype, [1, 1, 2, 2])
        y = h.make_tensor_value_info("y", dtype, [1, 2, 2, 2])
        weights = h.make_tensor("w", dtype, [2, 1, 1, 1], [.25, -.75])
        conv = h.make_node("Conv", ["x", "w"], ["y"], name="filters")
        graph = h.make_graph([conv], "filters", [x], [y], [weights])
        self.onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", 13)], ir_version=8), self.source)
        self.rows = [{"x": self.np.array([[[[v, 0], [.2, -.5]]]], self.np.float32)} for v in (1, -1, .6)]

    def session(self, path):
        """Use CPU independently of optional acceleration providers installed on the host."""
        return self.ort.InferenceSession(str(path), self.options, providers=["CPUExecutionProvider"])

    def test_real_weights_and_public_fp32(self):
        """Require physical low-precision weights, valid ONNX, and the original inference ABI."""
        before = self.source.read_bytes()
        reference = self.session(self.source).run(None, self.rows[-1])[0]
        for kind, tolerance in (("fp16", 1e-3), ("int8", .02)):
            with self.subTest(kind=kind):
                convert(self.source, kind, self.rows[:-1], self.target)
                self.assertEqual(self.source.read_bytes(), before)
                model = self.onnx.load(self.target)
                self.onnx.checker.check_model(model)
                weights = [w for w in model.graph.initializer if list(w.dims) == [2, 1, 1, 1]]
                dtype = self.onnx.TensorProto.FLOAT16 if kind == "fp16" else self.onnx.TensorProto.INT8
                self.assertEqual([w.data_type for w in weights], [dtype])
                if kind == "int8":
                    operators = {n.op_type for n in model.graph.node}
                    self.assertTrue({"QuantizeLinear", "DequantizeLinear"} <= operators)
                result = self.session(self.target).run(["y"], self.rows[-1])[0]
                self.assertEqual(result.dtype, self.np.float32)
                self.np.testing.assert_allclose(result, reference, rtol=0, atol=tolerance)

    def test_invalid_calibration_preserves_target(self):
        """Bad samples must not overwrite an existing valid target or publish partial output."""
        self.target.write_bytes(b"previous")
        for rows in ([], [{"unknown": self.rows[0]["x"]}], [{"x": self.np.array([self.np.nan])}]):
            with self.assertRaises(ValueError):
                convert(self.source, "int8", rows, self.target)
            self.assertEqual(self.target.read_bytes(), b"previous")
        with self.assertRaises(ValueError):
            convert(self.source, "fp8", self.rows, self.target)

    def test_source_is_immutable(self):
        """Reject in-place conversion even when the target is another hard link."""
        initial = self.source.read_bytes()
        with self.assertRaises(ValueError):
            convert(self.source, "fp16", [], self.source)
        os.link(self.source, self.target)
        with self.assertRaises(ValueError):
            convert(self.source, "fp16", [], self.target)
        self.assertEqual(self.source.read_bytes(), initial)

    def test_reject_requantization(self):
        """Converting a previously calibrated QDQ graph would invalidate its scales."""
        convert(self.source, "int8", self.rows[:-1], self.target)
        for kind in ("int8", "fp16"):
            with self.assertRaises(ValueError):
                convert(self.target, kind, self.rows, self.root / "again.onnx")

    def test_nanodet_repeated_scale(self):
        """Check duplicated cast handling and ordered fetches on the actual installed export."""
        source = model_path("vision", "nanodet.onnx")
        if not source.is_file():
            self.skipTest("Install NanoDet to exercise the shared Resize scales")
        base = self.session(source)
        feed = base.get_inputs()[0]
        row = {feed.name: self.np.zeros(feed.shape, self.np.float32)}
        convert(source, "fp16", [], self.target)
        session = self.session(self.target)
        self.assertEqual([o.name for o in session.get_outputs()], [o.name for o in base.get_outputs()])
        results = session.run(None, row)
        self.assertEqual(len(results), 6)
        for output in results:
            self.assertEqual(output.dtype, self.np.float32)
            self.assertTrue(self.np.isfinite(output).all())
