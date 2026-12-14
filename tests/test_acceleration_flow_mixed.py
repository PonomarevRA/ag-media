"""Contract tests for the offline, per-convolution mixed precision planner."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from voice_studio.core.optional_runtime import runtime_path


class MixedTests(unittest.TestCase):
    """Use a shared parameter and two distinct consumers to verify isolation."""

    @classmethod
    def setUpClass(cls):
        """Keep calibration dependencies optional outside the test environment."""
        root = Path(__file__).resolve().parents[1]
        paths = [root/"var/graphdeps", runtime_path("vision"), runtime_path("gigaam")]
        cls.enterClassContext(patch.object(sys, "path", list(map(str, paths)) + sys.path))
        try:
            import onnx
            import numpy as np
            import onnxruntime
        except ImportError as exc:
            raise unittest.SkipTest("Requires ONNX and ONNX Runtime") from exc
        from voice_studio import flow_mixed
        cls.mixed, cls.np, cls.onnx = flow_mixed, np, onnx

    def setUp(self):
        """Create a legacy model with a parameter also named as an optional input."""
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = self.folder/"original.onnx"
        helper = self.onnx.helper
        shape = [1, 1, 4, 4]
        weight = helper.make_tensor("W", 1, [1, 1, 1, 1], [.33333])
        ports = [helper.make_tensor_value_info(name, 1, shape) for name in ("X", "A", "B")]
        parameter = helper.make_tensor_value_info("W", 1, [1, 1, 1, 1])
        nodes = [helper.make_node("Conv", ["X", "W"], [label], name=label) for label in ("A", "B")]
        graph = helper.make_graph(nodes, "pair", [ports[0], parameter], ports[1:], [weight])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)], ir_version=8)
        self.onnx.save(model, self.source)
        self.model = self.mixed.precision._prepare(self.source, self.onnx)
        self.rows = [{"X": self.np.full(shape, i + .23456, self.np.float32)} for i in range(6)]

    def test_island_preserves_other_consumer(self):
        """Converting one consumer must not change FP32 inference on the other branch."""
        before = self.model.SerializeToString()
        changed = self.mixed.half_islands(self.model, [0])
        self.assertEqual(self.model.SerializeToString(), before)
        self.assertEqual([a.name for a in changed.graph.output], ["A", "B"])
        self.assertEqual([v.data_type for v in changed.graph.initializer], [1, 10])
        path = self.folder/"converted.onnx"
        self.onnx.save(changed, path)
        expected = self.mixed.engine.session(self.source).run(None, self.rows[0])
        actual = self.mixed.engine.session(path).run(None, self.rows[0])
        self.np.testing.assert_array_equal(expected[1], actual[1])
        self.assertFalse(self.np.array_equal(expected[0], actual[0]))
        self.assertEqual(actual[0].dtype, self.np.float32)

    def test_shared_half_weight_and_invalid_parameters(self):
        """Multiple consumers should reuse one half initializer, never emit Infinity."""
        combined = self.mixed.half_islands(self.model, [0, 1])
        self.assertEqual([v.data_type for v in combined.graph.initializer], [10])
        with self.assertRaises(ValueError):
            self.mixed.half_islands(self.model, [2])
        self.model.graph.initializer[0].float_data[0] = 100000.
        with self.assertRaises(ValueError):
            self.mixed.half_islands(self.model, [0])

    def test_real_search_does_not_touch_source(self):
        """Recover the unfused layers of an optional-weight export using actual CPU traces."""
        before = self.source.read_bytes()
        report, result = self.mixed.search(self.source, self.rows[:3], self.rows[3:], limit=2)
        self.assertEqual(report["unfused_conv_count"], 2)
        self.assertEqual(len(report["trials"]), 3)
        for row in report["trials"]:
            self.assertEqual(row["validation"]["comparisons"], 3)
        self.assertEqual(before, self.source.read_bytes())
        self.assertEqual(report["selected"] is None, result is None)

    def test_reject_leakage_and_slow_or_invalid_candidate(self):
        """A numerical failure cannot be offset by speed. Reject overlapping input sets."""
        with self.assertRaises(ValueError):
            self.mixed.search(self.source, self.rows[:3], self.rows[2:])
        rows = [dict(calibration=dict(ok=False, cost_ms=2)), dict(calibration=dict(ok=True, cost_ms=9.6))]
        self.assertIsNone(self.mixed.best(rows, dict(cost_ms=10)))
        rows.append(dict(calibration=dict(ok=True, cost_ms=9.4)))
        self.assertIs(self.mixed.best(rows, dict(cost_ms=10)), rows[-1])

    def test_no_second_attempt_after_validation_failure(self):
        """Held data should only veto a nominee. A runner-up never inherits the approval."""
        control = dict(ok=True, cost_ms=10)
        other = dict(ok=True, cost_ms=8)
        trials = [dict(layers=[i], calibration=dict(ok=True, cost_ms=5+i)) for i in range(3)]
        with patch.object(self.mixed, "evaluate", side_effect=[control, control, dict(ok=False), other, other]), \
             patch.object(self.mixed, "rank_layers", return_value=[dict(index=i) for i in range(2)]), \
             patch.object(self.mixed, "trial", side_effect=trials):
            report, result = self.mixed.search(self.source, self.rows[:3], self.rows[3:], limit=2)
        self.assertEqual(report["nominated"], [0])
        self.assertIsNone(report["selected"])
        self.assertIsNone(result)
