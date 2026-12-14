"""Contract checks for batch planning, graph rewriting and per-sample parity."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from voice_paths import model_path
from voice_studio.core.optional_runtime import runtime_path


class InspectionTests(unittest.TestCase):
    """Treat graph eligibility as a hypothesis and compare every output independently."""

    @classmethod
    def setUpClass(cls):
        """Use the host's optional model runtimes without requiring them at server import."""
        root = Path(__file__).resolve().parents[1]
        paths = [root / "var/graphdeps", runtime_path("vision"), runtime_path("gigaam")]
        cls.enterClassContext(patch.object(sys, "path", [str(p) for p in paths] + sys.path))
        try:
            import onnx
            import numpy
        except ModuleNotFoundError as error:
            if error.name not in {"onnx", "numpy"}:
                raise
            raise unittest.SkipTest("Requires ONNX and NumPy") from error
        from voice_studio.graph_runtime import inspect_graph
        cls.analyzer = inspect_graph
        cls.onnx = onnx
        cls.helper = onnx.helper
        cls.np = numpy

    def setUp(self):
        """Each test gets fresh destination paths and cannot replace installed weights."""
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = self.root / "source.onnx"
        self.target = self.root / "batch.onnx"

    def export(self, nodes, input_shape, output_shape, constants=()):
        """Build a minimal model in a format understood by the installed ONNX runtime."""
        x = self.helper.make_tensor_value_info("x", self.onnx.TensorProto.FLOAT, input_shape)
        y = self.helper.make_tensor_value_info("y", self.onnx.TensorProto.FLOAT, output_shape)
        graph = self.helper.make_graph(nodes, "unit_graph", [x], [y], initializer=constants)
        model = self.helper.make_model(graph, opset_imports=[self.helper.make_opsetid("", 13)])
        self.onnx.save(model, self.source)

    def test_dynamic_shape_and_ordered_metadata(self):
        """Symbolic dimensions are preserved except for the explicitly bound batch."""
        self.export([self.helper.make_node("Relu", ["x"], ["y"])], ["N", "time", 5], ["N", "time", 5])
        report = self.analyzer.describe(self.source)
        json.dumps(report)
        self.assertEqual(report["inputs"][0]["shape"], ["N", "time", 5])
        self.assertEqual(report["batch"]["mode"], "dynamic")
        self.analyzer.specialize(self.source, 4, self.target)
        for side in ("inputs", "outputs"):
            self.assertEqual(self.analyzer.describe(self.target)[side][0]["shape"], [4, "time", 5])

    def test_constant_shape_and_source_integrity(self):
        """Change only the structural tensor, leaving the model and learned scalar unchanged."""
        t = self.helper.make_tensor("literal", self.onnx.TensorProto.INT64, [2], [1, -1])
        weight = self.helper.make_tensor("w", self.onnx.TensorProto.FLOAT, [], [1.0])
        self.export([self.helper.make_node("Constant", [], ["dims"], value=t),
                     self.helper.make_node("Reshape", ["x", "dims"], ["flat"]),
                     self.helper.make_node("Mul", ["flat", "w"], ["y"])], [1, 2, 2], [1, 4], [weight])
        original = self.source.read_bytes()
        self.assertEqual(self.analyzer.describe(self.source)["batch"]["shape_constants"], 1)
        self.analyzer.specialize(self.source, 2, self.target)
        graph = self.onnx.load(self.target).graph
        self.assertEqual(self.onnx.numpy_helper.to_array(graph.node[0].attribute[0].t).tolist(), [2, -1])
        self.assertEqual(graph.initializer[0], weight)
        for existing in (self.source, self.target):
            with self.assertRaises(ValueError):
                self.analyzer.specialize(self.source, 4, existing)
        self.assertEqual(self.source.read_bytes(), original)

    def test_reject_sample_mixing(self):
        """A symbolic batch label alone does not establish sample independence."""
        cases = [("Softmax", {"axis": -2}), ("ReduceMean", {"axes": [0]}),
                 ("Transpose", {"perm": [1, 0]}), ("Flatten", {"axis": 0})]
        for kind, attrs in cases:
            with self.subTest(op=kind):
                self.export([self.helper.make_node(kind, ["x"], ["y"], **attrs)], ["N", 1], ["N", 1])
                report = self.analyzer.describe(self.source)["batch"]
                self.assertFalse(report["candidate"])
                self.assertTrue(report["reasons"])
                with self.assertRaises(ValueError):
                    self.analyzer.specialize(self.source, 2, self.target)
                self.assertFalse(self.target.exists())

    def test_reject_shared_shape_as_data(self):
        """A shape vector reused as a bias must not be changed during reshaping."""
        dims = self.helper.make_tensor("dims", self.onnx.TensorProto.INT64, [2], [1, 2])
        self.export([self.helper.make_node("Reshape", ["x", "dims"], ["flat"]),
                     self.helper.make_node("Cast", ["flat"], ["ints"], to=self.onnx.TensorProto.INT64),
                     self.helper.make_node("Add", ["ints", "dims"], ["biased"]),
                     self.helper.make_node("Cast", ["biased"], ["y"], to=self.onnx.TensorProto.FLOAT)],
                    [1, 2], [1, 2], [dims])
        with self.assertRaisesRegex(ValueError, "shape constant also used as data"):
            self.analyzer.specialize(self.source, 2, self.target)

    def test_batch_size_in_output_values(self):
        """Do not propagate a shape-based scalar that depends on the number of samples."""
        axis = self.helper.make_tensor("axis", self.onnx.TensorProto.INT64, [1], [0])
        self.export([self.helper.make_node("Shape", ["x"], ["shape"]),
                     self.helper.make_node("Gather", ["shape", "axis"], ["n"]),
                     self.helper.make_node("ReduceProd", ["n"], ["den"], keepdims=0),
                     self.helper.make_node("Cast", ["den"], ["float_den"], to=self.onnx.TensorProto.FLOAT),
                     self.helper.make_node("Div", ["x", "float_den"], ["y"])],
                    ["batch", 4], ["batch", 4], [axis])
        with self.assertRaisesRegex(ValueError, "depend on batch size"):
            self.analyzer.specialize(self.source, 2, self.target)

    def test_decline_external_initializer(self):
        """External weights should be recognized even when their backing file is missing."""
        w = self.onnx.numpy_helper.from_array(self.np.ones((4,), dtype=self.np.float32), "w")
        self.onnx.external_data_helper.set_external_data(w, location="missing.bin")
        w.ClearField("raw_data")
        self.export([self.helper.make_node("Mul", ["x", "w"], ["y"])], [1, 4], [1, 4], [w])
        with self.assertRaisesRegex(ValueError, "external data"):
            self.analyzer.specialize(self.source, 2, self.target)

    def test_invalid_width_and_corrupt_file(self):
        """Malformed inputs and invalid batch sizes never leave a candidate file."""
        self.source.write_bytes(b"not an onnx model")
        for width in (0, -1, True, 1.25, 2**31, 2):
            with self.assertRaises(ValueError):
                self.analyzer.specialize(self.source, width, self.target)
        self.assertFalse(self.target.exists())

    def test_local_weights(self):
        """Verify all available pinned graphs on distinct deterministic CPU samples."""
        try:
            import onnxruntime as rt
        except ImportError:
            self.skipTest("Requires ONNX Runtime")
        options = rt.SessionOptions()
        options.log_severity_level = 3
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        cases = [
            ("vision/nanodet.onnx", 6), ("vision/yunet.onnx", 12),
            ("vision/facial_expression_recognition_mobilefacenet_2022july.onnx", 1),
            ("vision/sface-int8.onnx", 1), ("diarization/embedding.onnx", 1),
        ]
        for relative, expected in cases:
            with self.subTest(model=relative):
                source = model_path(relative)
                if not source.is_file():
                    self.skipTest(f"Requires {relative}")
                digest = hashlib.sha256(source.read_bytes()).digest()
                target = self.root / source.name
                self.analyzer.specialize(source, 2, target)
                self.assertEqual(hashlib.sha256(source.read_bytes()).digest(), digest)
                original, batch = [rt.InferenceSession(str(p), sess_options=options,
                                                       providers=["CPUExecutionProvider"]) for p in (source, target)]
                port = batch.get_inputs()[0]
                shape = [d if isinstance(d, int) else 80 for d in port.shape]
                self.assertEqual(shape[0], 2)
                data = self.np.random.default_rng(42).standard_normal(shape, dtype=self.np.float32)
                reference = [original.run(None, {port.name: data[i:i+1]}) for i in range(2)]
                result = batch.run(None, {port.name: data})
                self.assertEqual(len(result), expected)
                for index, values in enumerate(result):
                    self.assertTrue(self.np.isfinite(values).all())
                    for lane in range(2):
                        expected_values = reference[lane][index]
                        self.np.testing.assert_allclose(values[lane:lane+1], expected_values,
                                                        atol=1e-4, rtol=1e-4, equal_nan=False)
