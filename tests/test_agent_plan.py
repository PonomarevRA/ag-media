"""Validate external edit lists using synthetic video evidence and no real transcripts."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from voice_studio.graph.agent_plan import validate_plan
from voice_studio.graph.media_graph_store import MediaGraphStore, identify


def asset(key, kind, digest, **extra):
    """Declare an available five-second asset independent of the reference clock."""
    return {"id": key, "kind": kind, "sha256": digest * 64, "duration_ms": 5000, "permitted": True, **extra}


def clip(track, start, end, key, offset, node="screen"):
    """Use a short reference interval even when the resulting clip has a different length."""
    return {"track": track, "start_ms": start, "end_ms": end, "asset_id": key,
            "asset_start_ms": offset, "asset_end_ms": offset + end - start,
            "reference": {"start_ms": 4000, "end_ms": 4400, "node_ids": [node]}}


def ui_tutorial():
    """A screen tutorial cuts between two controls during one continuous voice recording."""
    return {"duration_ms": 2000,
            "assets": [asset("controls", "video", "a"), asset("guide", "audio", "b", speech_ms=[[900, 2400]])],
            "clips": [clip("video", 0, 900, "controls", 100),
                      clip("video", 900, 2000, "controls", 3000),
                      clip("voice", 200, 1800, "guide", 850, "speech")]}


def presenter_story():
    """The author's delivery combines a silent portrait take, a detail to film and their own voice."""
    return {"duration_ms": 2500,
            "assets": [asset("portrait", "video", "c"), asset("narration", "audio", "d", speech_ms=[[100, 800]])],
            "clips": [clip("voice", 100, 800, "narration", 100, "speech"),
                      {"track": "video", "start_ms": 1500, "end_ms": 2500, "shot_id": "author_detail",
                       "reference": {"start_ms": 4900, "end_ms": 5100, "node_ids": ["cut"]}},
                      clip("video", 0, 1500, "portrait", 300, "speech")]}


class AgentPlanTests(TestCase):
    def setUp(self):
        """Publish typed, timed nodes and one point marker to the real immutable store."""
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "reference.mov"
        self.path.write_bytes(b"reference clip")
        self.source = identify(self.path)
        self.store = MediaGraphStore(self.path.parent / "graphs")
        nodes = [{"id": key, "kind": kind, "startMs": start, "endMs": end,
                  "label": "Private reference dialogue", "data": {}}
                 for key, kind, start, end in (("screen", "ui_element", 3800, 4200),
                                                ("speech", "utterance", 3900, 4600),
                                                ("cut", "frame_change", 5000, 5000))]
        graph = {"nodes": nodes, "edges": []}
        self.snapshot = self.store.publish(self.source, {"kind": "video", "durationMs": 6000},
                                           graph, "en", {})["snapshotId"]

    def check(self, plan):
        """Never expose a source path, dialogue, or an asset digest in validation results."""
        result = validate_plan(self.store, self.snapshot, plan)
        output = json.dumps(result)
        for forbidden in ("Private reference dialogue", str(self.path), self.source["sha256"], "a" * 64):
            self.assertNotIn(forbidden, output)
        return result

    def invalid(self, plan, code):
        """Require a specific actionable issue without relying on ordering of independent checks."""
        result = self.check(plan)
        self.assertFalse(result["valid"])
        self.assertFalse(result["ready"])
        self.assertIn(code, [entry["code"] for entry in result["issues"]])

    def test_ui_tutorial_allows_picture_cuts_voice_silence_and_overlay(self):
        """Separate picture and sound tracks need not share output boundaries."""
        plan = ui_tutorial()
        plan["clips"].append(clip("overlay", 700, 1100, "controls", 3000))
        plan["clips"].append(clip("music", 0, 2000, "bed", 0))
        plan["assets"].append(asset("bed", "audio", "e", speech_ms=[]))
        result = self.check(plan)
        self.assertTrue(result["ready"], result)
        self.assertEqual(result["issues"], [])
        self.assertEqual(result["duration_ms"], 2000)

    def test_personal_presentation_awaits_extra_footage(self):
        """A deliberate filming placeholder is valid but still requires media before rendering."""
        plan = presenter_story()
        result = self.check(plan)
        self.assertTrue(result["valid"], result)
        self.assertFalse(result["ready"])
        self.assertEqual(result["shot_list"], [{"clip": 1, "shot_id": "author_detail", "track": "video",
                                               "start_ms": 1500, "end_ms": 2500, "duration_ms": 1000}])
        plan["clips"][1] = clip("video", 1500, 2500, "portrait", 2500, "speech")
        self.assertTrue(self.check(plan)["ready"])

    def test_reference_intervals_and_every_node_are_checked(self):
        """Unknown, disjoint and right-endpoint node anchors cannot pass as evidence."""
        for start, end, nodes, code in ((3900, 6100, ["screen"], "reference_range"),
                                       (4000, 4400, ["screen", "missing"], "reference_node_mismatch"),
                                       (4200, 4400, ["screen"], "reference_node_mismatch"),
                                       (4900, 5000, ["cut"], "reference_node_mismatch")):
            with self.subTest(nodes=nodes):
                plan = ui_tutorial()
                plan["clips"][0]["reference"] = {"start_ms": start, "end_ms": end, "node_ids": nodes}
                self.invalid(plan, code)
        self.path.write_bytes(b"changed")
        self.invalid(ui_tutorial(), "reference_unavailable")

    def test_conflicts_gaps_bounds_and_missing_assets(self):
        """Probe one clock error or track conflict at a time."""
        for changes, code in (({"asset_id": "lost"}, "missing_asset"),
                              ({"asset_id": "guide"}, "wrong_asset_kind"),
                              ({"asset_end_ms": 5001}, "asset_range"),
                              ({"asset_start_ms": 99}, "duration_mismatch"),
                              ({"end_ms": 2200}, "result_range"),
                              ({"shot_id": "also_asset"}, "invalid_shot"),
                              ({"end_ms": 850, "asset_end_ms": 950}, "gap"),
                              ({"end_ms": 901, "asset_end_ms": 1001}, "overlap"),
                              ({"start_ms": False}, "schema"), ({"start_ms": 0.0}, "schema"),
                              ({"script": "do not pass arbitrary instructions"}, "schema")):
            with self.subTest(changes=changes):
                plan = ui_tutorial()
                plan["clips"][0].update(changes)
                self.invalid(plan, code)
        plan = ui_tutorial()
        plan["clips"].append(clip("voice", 500, 900, "guide", 0, "speech"))
        self.invalid(plan, "overlap")

    def test_assets_require_permissions_and_separate_originals(self):
        """Reject a renamed byte-identical reference as well as ambiguous inventory entries."""
        for changes, code in (({"permitted": False}, "asset_not_permitted"),
                              ({"sha256": self.source["sha256"].upper()}, "reference_reused"),
                              ({"id": "guide"}, "duplicate_asset")):
            plan = ui_tutorial()
            plan["assets"][0].update(changes)
            self.invalid(plan, code)
        plan = ui_tutorial()
        del plan["assets"][1]["speech_ms"]
        self.invalid(plan, "missing_speech_map")
        plan["assets"][1]["speech_ms"] = [[100, 5300]]
        self.invalid(plan, "speech_range")

    def test_audio_trim_checks_both_edges_and_continuous_join(self):
        """An uninterrupted source split is safe, a jump or silence within speech is not."""
        for offset in (500, 1000):
            plan = ui_tutorial()
            plan["clips"][2] = clip("voice", 200, 1800, "guide", offset, "speech")
            self.invalid(plan, "speech_cut")
        plan = ui_tutorial()
        plan["clips"][2:] = [clip("voice", 200, 1000, "guide", 850, "speech"),
                              clip("voice", 1000, 1800, "guide", 1650, "speech")]
        self.assertTrue(self.check(plan)["ready"])
        plan["clips"][3] = clip("voice", 1000, 1800, "guide", 1700, "speech")
        self.invalid(plan, "speech_cut")
        plan["clips"][3] = clip("voice", 1100, 1900, "guide", 1650, "speech")
        self.invalid(plan, "speech_cut")

    def test_production_and_fulfillment(self):
        """Do not publish graph edits when mapping the reference onto original footage."""
        from voice_studio.graph.editor_context import context
        from voice_studio.graph.editor_ledger import resolve, append
        from voice_studio.graph.production_map import production_view
        from voice_studio.graph.agent_trace import bind, traverse

        scope = dict(workspace="work", project="p", draft="short", snapshot_id=self.snapshot, duration_ms=2500)
        draft = resolve(self.store, **scope)
        append(self.store, draft, dict(object_id="detail", field="text", value="Coffee",
               request_id="test", action="set", expected_revision=0), trusted=True)
        meta = dict(scope=scope, version=context(self.store, scope)["version"],
                    clip_ids=["speech", "detail", "intro"],
                    story={"objects": {"detail": {"text": "Coffee"}}})
        plan = presenter_story()
        plan["clips"][0]["reference"] = {"original": True}
        package = dict(plan=plan, editorial=meta, techniques={"detail": "contrast"})
        view = production_view(self.store, self.snapshot, package)
        self.assertFalse(view["validation"]["ready"])
        self.assertEqual(view["validation"]["shot_list"][0]["shot_id"], "author_detail")
        self.assertEqual(view["scenes"][1]["basis"], "hypothesis")
        self.assertIsNone(view["scenes"][0]["reference"])
        self.assertEqual(view["scenes"][2]["overlapping_tracks"], ["speech"])
        self.assertFalse(view["published"])
        plan["clips"][1] = clip("video", 1500, 2500, "portrait", 2500, "screen")
        filled = production_view(self.store, self.snapshot, package)
        self.assertTrue(filled["validation"]["ready"])
        bind(self.store, draft, filled["suggested_links"], 0, expected_editor_revision=1)
        traced = traverse(self.store, draft, dict(kind="clip", id="detail"))
        self.assertEqual([e["relation"] for e in traced["edges"]], ["motivated_by", "supported_by"])
        package["techniques"]["speech"] = "invented"
        with self.assertRaises(ValueError):
            production_view(self.store, self.snapshot, package)

    def test_reordered_clips_keep_independent_clocks(self):
        from voice_studio.graph.editor_context import context
        from voice_studio.graph.editor_ledger import resolve, append
        from voice_studio.graph.production_map import production_view

        scope = dict(workspace="work", project="p", draft="ui", snapshot_id=self.snapshot, duration_ms=2000)
        draft = resolve(self.store, **scope)
        append(self.store, draft, dict(object_id="open", field="start_ms", value=0,
               request_id="test", action="set", expected_revision=0), trusted=True)
        plan = ui_tutorial()
        plan["clips"].append(clip("overlay", 50, 850, "controls", 0))
        meta = dict(scope=scope, version=context(self.store, scope)["version"],
                    clip_ids=["open", "menu", "speech", "caption"])
        package = dict(plan=plan, editorial=meta)
        first = production_view(self.store, self.snapshot, package)
        self.assertTrue(first["validation"]["ready"])
        self.assertEqual(first["scenes"][0]["overlapping_tracks"], ["speech", "caption"])
        plan["clips"][0].update(start_ms=1100, end_ms=2000)
        plan["clips"][1].update(start_ms=0, end_ms=1100)
        after = production_view(self.store, self.snapshot, package)
        self.assertFalse(after["validation"]["ready"])
        self.assertTrue(after["validation"]["technical_ready"])
        for key in ("asset", "reference", "id"):
            self.assertEqual(first["scenes"][0][key], after["scenes"][0][key])
        self.assertEqual(after["scenes"][0]["overlapping_tracks"], ["speech"])
