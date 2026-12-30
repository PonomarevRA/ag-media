"""Verify cross-model attribution and guardrails on real scene-worker entry points."""

import importlib.util
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from voice_studio.graph.media_graph_model import build_graph
from voice_studio.mod_runtime import animal_review_asset
from voice_studio.vision.scene.animal_review import AnimalReview


def hit(label="cow", score=.58, box=(.12, .31, .61, .59)):
    """Return one normalized detector proposal."""
    return {"label": label, "score": score, "box": list(box)}


class ReviewPolicy(TestCase):
    """Installing a model must not override a deliberate choice."""

    def test_no_override_for_explicit_or_disabled_provider(self):
        snapshot = Mock()
        snapshot.to_wire.return_value = {"selections": {"vision.objects": "builtin.nanodet"}}
        self.assertIsNone(animal_review_asset(snapshot))
        snapshot.to_wire.return_value = {"selections": {}}
        snapshot.provenance.return_value = [
            {"modId": "builtin.nanodet", "enabled": True, "origin": "builtin"},
            {"modId": "builtin.picodet", "enabled": False, "origin": "builtin"}]
        self.assertIsNone(animal_review_asset(snapshot))

    def test_mixed_sources_are_kept_per_observation(self):
        horse = dict(hit("horse", .87), verifiedBy="picodet", primaryLabel="cow", primaryScore=.55)
        scene = {"stages": {"nanodet": "ok"}, "frames": [
            {"timeMs": 50, "objects": [horse, hit("car", .78)]},
            {"timeMs": 250, "objects": [horse]}]}
        graph = build_graph({"sceneEvidence": scene}, kind="video", duration_ms=3000)
        seen = {n["label"]: n["data"] for n in graph["nodes"] if n["kind"] == "object_observation"}
        self.assertEqual(seen["car"]["source"], "nanodet")
        self.assertEqual(seen["horse"]["source"], "picodet")
        self.assertEqual(seen["horse"]["primaryLabel"], "cow")
        self.assertEqual(seen["horse"]["primaryScore"], .55)
        frames = {n["id"]: n["data"]["sources"] for n in graph["nodes"] if n["kind"] == "frame"}
        self.assertCountEqual(frames["frame:50"], ["nanodet", "picodet"])
        self.assertEqual(frames["frame:250"], ["picodet"])


@skipUnless(importlib.util.find_spec("cv2"), "requires vision runtime")
class ReviewTests(TestCase):
    """Only fresh, compatible secondary detections can affect the timeline."""

    def setUp(self):
        import cv2

        self.review = AnimalReview(cv2)
        self.detector = Mock()
        self.detector.detect.return_value = [hit("horse", .9)]
        self.load = self.enterContext(patch.object(self.review, "_load", return_value=self.detector))

    def check(self, items, stamp=100, shot=1):
        return self.review.check(None, {"timeMs": stamp, "shot": shot}, items)

    def test_no_extra_work_for_empty_small_strong_or_unrelated(self):
        for items in ([], [hit("chair")], [hit(score=.92)], [hit(box=(0, 0, .1, .1))]):
            self.assertIs(self.check(items), items)
        self.load.assert_not_called()

    def test_disagreement_requires_a_large_margin_and_overlap(self):
        for proposal in (hit("horse", .63), hit("horse", .91, (.82, .3, .15, .4)), hit("truck", .95)):
            self.detector.detect.return_value = [proposal]
            items = [hit()]
            self.assertIs(self.check(items), items)
        self.detector.detect.return_value = [hit("horse", .96)]
        items = [hit(), hit("sheep")]
        self.assertIs(self.check(items), items)

    def test_fresh_measurements_only_and_no_crossing_a_cut(self):
        first = self.check([hit(), hit("chair")])
        self.assertEqual([o["label"] for o in first], ["horse", "chair"])
        self.assertEqual(first[0]["primaryLabel"], "cow")
        self.assertEqual(self.check([], 400)[0]["label"], "horse")
        self.assertEqual(self.check([], 500, 2), [])
        self.check([hit("sheep")], 700, 2)
        self.assertEqual(self.check([], 1600, 2), [])
        self.assertEqual(self.review.accepted, 3)
        self.load.assert_called_once()

    def test_failure_preserves_primary_and_disables_retries(self):
        self.detector.detect.side_effect = ValueError("bad verifier")
        items = [hit()]
        self.assertIs(self.check(items), items)
        self.assertIs(self.check(items, 200), items)
        self.assertEqual(self.detector.detect.call_count, 1)
