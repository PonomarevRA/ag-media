"""Exercise planner, buffer and release invariants on real CPU kernels."""
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch

from voice_studio.core.optional_runtime import runtime_path


class GraphTests(unittest.TestCase):
    """Use a tiny graph to test the same publication and execution code as large models."""

    @classmethod
    def setUpClass(cls):
        """Keep deployment independent of mandatory server dependencies."""
        base = Path(__file__).resolve().parents[1]
        extras = [str(base/"var/graphdeps"), str(runtime_path("vision")), str(runtime_path("gigaam"))]
        cls.enterClassContext(patch.object(sys, "path", extras + sys.path))
        try:
            import onnx
            import numpy as np
            import onnxruntime
        except ImportError:
            raise unittest.SkipTest("Optional ONNX analysis dependencies missing")
        from voice_studio.graph_runtime import engine, buffers, quality, tune, profile, inspect_graph
        cls.np, cls.onnx = np, onnx
        cls.engine, cls.buffers = engine, buffers
        cls.quality, cls.tune, cls.profile, cls.inspect = quality, tune, profile, inspect_graph

    def setUp(self):
        """Generate per-test weights with deterministic, distinguishable output rows."""
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = self.root/"base.onnx"
        helper = self.onnx.helper
        ports = [helper.make_tensor_value_info(name, 1, [1, 3]) for name in ("X", "Y")]
        graph = helper.make_graph([helper.make_node("Relu", ["X"], ["Y"])], "small", ports[:1], ports[1:])
        self.onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)], ir_version=8),
                       self.source)
        self.rows = [{"X": self.np.array([[-i, 1, i]], self.np.float32)} for i in range(1, 6)]

    def test_pool_exclusive_eviction_and_error(self):
        """Leased arrays cannot be evicted. Failed requests return all leased storage."""
        pool = self.buffers.TensorPool(32)
        with pool.lease((4,), "f4") as a:
            with pool.lease((4,), "f4") as b:
                self.assertFalse(self.np.shares_memory(a, b))
                with self.assertRaises(MemoryError):
                    with pool.lease((1,), "f4"):
                        self.fail()
        with self.assertRaises(ValueError):
            with pool.lease((4,), "f4"):
                raise ValueError("aborted")
        with pool.lease((32,), "u1"):
            self.assertEqual(pool.usage()["active"], 32)
        self.assertEqual(pool.usage()["hits"], 1)
        self.assertEqual(pool.usage()["active"], 0)
        self.assertEqual(pool.usage()["allocated"], 32)

    def test_batch_rows_and_tail(self):
        """A deployed batch of two must preserve order and use a scalar final item."""
        path = self.root/"two.onnx"
        self.inspect.specialize(self.source, 2, path)
        self.publish(path)
        model = self.profile.AutoModel(self.source, self.root)
        self.assertEqual(model.width, 2)
        results = model.predict(self.rows)
        self.assertEqual(len(results), 5)
        for i, outputs in enumerate(results):
            self.np.testing.assert_array_equal(outputs[0], [[0, 1, i+1]])
        with patch.object(model.fast, "predict", side_effect=RuntimeError("kernel")):
            again = model.predict(self.rows)
        self.assertIsNone(model.fast)
        for a,b in zip(results, again, strict=True):
            self.np.testing.assert_array_equal(a[0], b[0])

    def publish(self, target):
        """Build a fixture report with no executable path or operator input."""
        signature = self.profile.signature(self.source)
        report = dict(source_sha256=signature["model"], host=signature["host"], ceiling_ms=10,
                      selected=dict(kind="fp32", cost_ms=7, provider=self.engine.CPU, width=2, ok=True))
        self.profile.save(self.source, target, report, self.root)

    def test_stale_signature_and_corrupt_candidate(self):
        """Changing hardware or content always selects the original graph."""
        path = self.root/"two.onnx"
        self.inspect.specialize(self.source, 2, path)
        self.publish(path)
        with patch.object(self.profile.policy, "host", return_value="other"):
            self.assertIsNone(self.profile.resolve(self.source, self.root))
        candidate, _ = self.profile.resolve(self.source, self.root)
        candidate.write_bytes(b"corrupt")
        self.assertIsNone(self.profile.AutoModel(self.source, self.root).fast)

    def test_quality_rejects_leakage_and_errors(self):
        """A single altered output or recycled calibration frame blocks release."""
        q = self.quality
        with self.assertRaises(ValueError):
            q.validate_inputs(self.rows[:2], self.rows[1:])
        with self.assertRaises(ValueError):
            q.validate_inputs(self.rows[:1], self.rows[1:2]*2)
        v = self.rows[0]["X"]
        with self.assertRaises(ValueError):
            q.compare([v], [v.astype("f8")])
        with self.assertRaises(ValueError):
            q.compare([v], [v * self.np.nan])
        self.assertFalse(q.compare([v,v], [v,v+1])[0])
        self.assertIsNone(self.tune.winner([dict(ok=False, cost_ms=1), dict(ok=True,cost_ms=9.9)], 10))

    def test_reversed_batch_and_semantic_gate(self):
        """Numeric agreement does not override an application decision mismatch."""
        path = self.root/"batch.onnx"
        self.inspect.specialize(self.source, 2, path)
        runner = self.engine.Runner(self.engine.session(path))
        reference = [[self.np.maximum(r["X"],0)] for r in self.rows[:4]]
        result = self.quality.evaluate(runner, self.rows[:4], reference, 2, lambda i, y: i != 2)
        self.assertFalse(result["ok"])
        self.assertEqual((result["comparisons"], result["task_failures"]), (8,2))
        self.assertEqual(result["numerical_failures"], 0)

    def test_rounding_guard(self):
        """Recheck the two midpoint classes observed in the video audit."""
        from voice_studio.vision.scene_objects import unstable_rounding
        self.assertTrue(unstable_rounding(.3955001, [.3797]))
        self.assertTrue(unstable_rounding(.395, [.3797501]))
        self.assertFalse(unstable_rounding(.395, [.3797]))
