"""Exercise reference resolution and window parity on immutable Studio snapshots."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from voice_studio.graph.agent_evidence import evidence_page
from voice_studio.graph.agent_occurrence import occurrence_reference, rebind_occurrence
from voice_studio.graph.agent_plan import validate_plan
from voice_studio.graph.media_graph_store import MediaGraphStore, identify


def node(key, start=100, end=100, kind="text_observation", label="private", **data):
    """
    Make a timed observation with arbitrary producer data, including zero-length points.
    """
    return dict(id=key, kind=kind, startMs=start, endMs=end, label=label, data=data)


class OccurrenceTests(TestCase):
    def setUp(self):
        """
        Isolate each test in a local catalog with a source that can be replaced.
        """
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.store = MediaGraphStore(Path(folder.name) / "graphs")
        self.source = Path(folder.name) / "video"
        self.source.write_bytes(b"source")

    def publish(self, *nodes, edges=(), duration=1000, **provenance):
        """
        Publish caller-provided nodes, edges and analysis settings on the source clock.
        """
        media = dict(kind="video", durationMs=duration)
        graph = dict(nodes=nodes, edges=edges)
        return self.store.publish(identify(self.source), media, graph, "en", provenance)["snapshotId"]

    def reference(self, snapshot, key="a"):
        """
        Simulate the full JSON round trip of a saved project reference.
        """
        ref = occurrence_reference(self.store, "workspace/project", snapshot, key)
        return json.loads(json.dumps(ref))

    def review(self, target, ref, graph="workspace/project"):
        """
        Verify an uncertain mapping cannot supply a usable target pointer.
        """
        result = rebind_occurrence(self.store, graph, target, ref)
        self.assertEqual(result["status"], "review")
        self.assertIsNone(result["reference"])
        return result["reason"]

    def test_renumbered_visit_and_neighbor(self):
        """
        Ignore numbering and telemetry, preserve the visit, region and measured context.
        """
        def visit(prefix, region="menu", elapsed=2):
            """
            Number both a visible element and its parent independently in each snapshot.
            """
            screen = "screen:" + prefix
            return self.publish(
                node(prefix, kind="ui_element", box=[.1, .2, .3, .4], screenId=screen),
                node("other-box", kind="ui_element", box=[.5, .2, .3, .4], screenId=screen),
                node(screen, kind="screen_region", label=region),
                node("later", 200, 200, kind="ui_element", box=[.1, .2, .3, .4]),
                edges=[(prefix, "in_screen", screen), ("other-box", "in_screen", screen)],
                sceneStageMs=elapsed)

        old, new = visit("a"), visit("b", elapsed=8)
        path = self.store.root / (old + ".sqlite")
        digest = sha256(path.read_bytes()).hexdigest()
        ref = self.reference(old)
        self.assertNotIn("private", str(ref))
        self.assertNotIn(str(self.source), str(ref))
        self.assertEqual(ref["box"], [.1, .2, .3, .4])
        self.assertEqual(rebind_occurrence(self.store, ref["graphId"], old, ref)["status"], "exact")
        rebound = rebind_occurrence(self.store, ref["graphId"], new, ref)
        self.assertEqual(rebound["status"], "rebound")
        self.assertEqual(rebound["reference"], self.reference(new, "b"))
        self.assertEqual(rebound["original"], ref)
        self.assertEqual(rebound["reference"]["occurrenceId"], ref["occurrenceId"])
        self.assertEqual(digest, sha256(path.read_bytes()).hexdigest())
        self.assertEqual(self.review(visit("c", "other menu"), ref), "no_match")

    def test_duplicate_in_either_version(self):
        """
        Allow direct audit of a duplicate but reject both one-to-many and many-to-one.
        """
        single = self.publish(node("a"))
        double = self.publish(node("a"), node("b"))
        ref = self.reference(double)
        self.assertEqual(rebind_occurrence(self.store, ref["graphId"], double, ref)["status"], "exact")
        self.assertEqual(self.review(double, dict(ref, nodeId="b")), "reference_mismatch")
        self.assertEqual(self.review(single, ref), "ambiguous_original")
        self.assertEqual(self.review(double, self.reference(single)), "ambiguous_target")

    def test_nested_ui_and_connection_ordinals(self):
        """
        Rebind renumbered controls while preserving parent content and endpoint order.
        """
        def diagram(screen, parent, child, title="toolbar", reverse=False):
            """
            Build a region with its nested control and one directed connection.
            """
            first, second = (child, parent) if reverse else (parent, child)
            region_id = f"screen_region:100:{screen}"
            prefix = f"ui_element:100:{screen}:"
            wire = f"ui_connection:100:{screen}:0"
            return self.publish(
                node(region_id, kind="screen_region"),
                node(prefix + str(parent), kind="ui_element", label=title, screenId=region_id),
                node(prefix + str(child), kind="ui_element", screenId=region_id, parentElement=parent),
                node(wire, kind="ui_connection", screenId=region_id, **{"from": first, "to": second}),
                edges=[(prefix + str(parent), "in_screen", region_id),
                       (prefix + str(child), "in_screen", region_id),
                       (prefix + str(child), "in_ui_component", prefix + str(parent)),
                       (wire, "in_screen", region_id),
                       (wire, "endpoint_a", prefix + str(first)),
                       (wire, "endpoint_b", prefix + str(second))])

        old, new = diagram(0, 2, 5), diagram(1, 1, 4)
        changed = diagram(1, 1, 4, title="other toolbar")
        for key, target in [("ui_element:100:0:5", "ui_element:100:1:4"),
                            ("ui_connection:100:0:0", "ui_connection:100:1:0")]:
            with self.subTest(key=key):
                ref = self.reference(old, key)
                result = rebind_occurrence(self.store, ref["graphId"], new, ref)
                self.assertEqual(result["status"], "rebound")
                self.assertEqual(result["reference"], self.reference(new, target))
                self.assertEqual(self.review(changed, ref), "no_match")
        self.review(diagram(1, 1, 4, reverse=True), self.reference(old, "ui_connection:100:0:0"))

    def test_dangling_ordinals_are_not_ignored(self):
        """
        Keep an ordinal when no measured relation supplies its meaning.
        """
        old = self.publish(node("a", kind="ui_connection", **{"from": 1, "to": 2}))
        other = self.publish(node("a", kind="ui_connection", **{"from": 2, "to": 1}))
        self.assertEqual(self.review(other, self.reference(old)), "no_match")

    def test_cyclic_ui_parent_is_unresolved(self):
        """
        Decline binding when the parent relation loops back to its child.
        """
        child = node("a", kind="ui_element")
        old = self.publish(child)
        malformed = self.publish(child, edges=[("a", "in_ui_component", "a")])
        self.review(malformed, self.reference(old))

    def test_scene_split_merge_and_renumbering(self):
        """
        Use the interval instead of Studio's generated shot number.
        """
        before = self.publish(node("a", 0, 800, "shot", "Shot 1"))
        split = self.publish(node("b", 0, 400, "shot", "Shot 1"), node("c", 400, 800, "shot", "Shot 2"))
        merged = self.publish(node("d", 0, 800, "shot", "Shot 2"))
        ref = self.reference(before)
        self.assertEqual(self.review(split, ref), "no_match")
        self.assertEqual(self.review(merged, self.reference(split, "b")), "no_match")
        self.assertEqual(rebind_occurrence(self.store, ref["graphId"], merged, ref)["status"], "rebound")

    def test_invalid_scope_version_and_payload(self):
        """
        Re-read the old observation and compare the full structure, even on a direct hit.
        """
        old = self.publish(node("a"))
        ref = self.reference(old)
        self.review(old, ref, "workspace/other")
        self.review(old, dict(ref, graphId="workspace/other"), "workspace/other")
        for key, value in [("schemaVersion", "2"), ("startMs", 100.0), ("nodeId", "absent"),
                           ("evidenceDigest", "wrong"), ("snapshotId", "../other")]:
            with self.subTest(key=key):
                self.review(old, dict(ref, **{key: value}))
        self.review(self.publish(node("a", label="changed")), ref)
        self.review(self.publish(node("a", 101, 101)), ref)
        self.review(self.publish(node("a"), duration=1001), ref)
        self.review(self.publish(node("a"), modelVersion=2), ref)
        self.review(self.publish(node("a"), progress={"partial": True}), ref)
        with self.assertRaises(ValueError):
            self.reference(self.publish(node("a", None, None)))

    def test_same_path_replaced(self):
        """
        Changed bytes cannot inherit the binding, even when name and size remain equal.
        """
        old = self.publish(node("a"))
        ref = self.reference(old)
        self.source.write_bytes(b"source".upper())
        other = self.publish(node("a"))
        self.review(old, ref)
        self.review(other, ref)
        self.assertEqual(self.store.overview(old)["sourceSha256"], ref["sourceSha256"])

    def test_other_file_same_observation(self):
        """
        Require a matching source digest even while both files remain readable.
        """
        old = self.publish(node("a"))
        self.source = self.source.with_name("other")
        self.source.write_bytes(b"other file")
        self.assertEqual(self.review(self.publish(node("b")), self.reference(old)), "source_mismatch")

    def test_point_and_interval_parity(self):
        """
        Match all three reads for both window edges and ties across every page break.
        """
        bounds = [(100, 100), (50, 100), (100, 130), (200, 200), (100, 100),
                  (199, 201), (200, 250), (50, 101), (99, 99)]
        snapshot = self.publish(*(node(str(i), *pair) for i, pair in enumerate(bounds)))
        expected = ["7", "0", "2", "4", "5"]
        for size in range(1, len(expected) + 2):
            seen, events = [], []
            after = 0
            while after is not None:
                page = self.store.timeline(snapshot, 100, 200, limit=size, after=after)
                seen.extend(item["id"] for item in page["nodes"])
                after = page["nextAfter"]
            self.assertEqual(seen, expected)
            after = 0
            while after is not None:
                page = evidence_page(self.store, snapshot, 100, 200, "ui", limit=size, after=after)
                self.assertEqual(page["counts"]["text_observation"], len(expected))
                events.extend(item[0] for item in page["events"])
                after = page["nextAfter"]
            self.assertEqual(events, expected)
        for i in range(len(bounds)):
            ref = dict(start_ms=100, end_ms=200, node_ids=[str(i)])
            clip = dict(track="video", start_ms=0, end_ms=100, shot_id="s", reference=ref)
            result = validate_plan(self.store, snapshot, dict(duration_ms=100, assets=[], clips=[clip]))
            self.assertEqual(result["valid"], str(i) in expected, result)
            if str(i) not in expected:
                self.assertEqual(result["issues"], [{"code": "reference_node_mismatch", "clip": 0}])
