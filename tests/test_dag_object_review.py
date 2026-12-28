"""Only the source measurements consumed by the crop worker invalidate the review."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from voice_studio.graph.media_analysis_revolver import AnalysisRevolver
from voice_studio.graph.media_object_review import review_objects
from voice_studio.graph.media_stage_cache import IncrementalStages


class PartialReview(unittest.TestCase):
    @patch.dict("os.environ", {"AG_DAG_PARTIAL": "1"})
    @patch("voice_studio.graph.media_graph_model.object_layers", return_value={})
    @patch("voice_studio.vision.object_reconciliation.prepare_object_reconciliation")
    def test_delta(self, worker, layers):
        """Text changes survive cache hits, geometry and model changes invalidate them."""
        def measure(source, data):
            """Record an object witness without accepting unrelated input fields."""
            sample = deepcopy(data["sceneEvidence"])
            self.assertEqual(set(sample["frames"][0]), {"objects", "timeMs"})
            sample["frames"][0]["objects"][0]["objectEdgeProfile"] = [4]
            return {"sceneEvidence":sample, "objectReconciliationEvidence":{"status":"measured"}}

        worker.side_effect = measure
        with TemporaryDirectory() as root:
            for turn, (txt, x, revision, count) in enumerate([
                    ("A", 1, "v1", 1), ("B", 1, "v1", 1), ("B", 2, "v1", 2), ("B", 2, "v2", 3)]):
                frame = {"timeMs": 1, "text": [txt], "objects": [{"label": "car", "box": [x, 0, 4, 4]}]}
                scene = {"frames": [frame], "interfaceMs": turn}
                cache = IncrementalStages(AnalysisRevolver(Path(root)), revision)
                result = review_objects(Path("clip"), {"sceneEvidence":scene}, cache, emit=lambda _: None)
                updated = result["sceneEvidence"]["frames"][0]
                self.assertEqual(updated["text"], [txt])
                self.assertEqual(updated["objects"][0]["objectEdgeProfile"], [4])
                self.assertEqual(result["sceneEvidence"]["interfaceMs"], turn)
                self.assertEqual(worker.call_count, count)
        self.assertEqual(layers.call_count, 4)
