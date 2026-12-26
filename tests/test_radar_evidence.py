"""Verify the evidence contract independently of any OCR engine."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from voice_studio.graph.media_graph_evidence import find_evidence
from voice_studio.graph.media_graph_store import MediaGraphStore, identify


class EvidenceTests(TestCase):
    def setUp(self):
        """Include earlier hits and a boundary hit that must not consume an in-window page."""
        root = Path(self.enterContext(TemporaryDirectory()))
        self.source = root / "fixture.mp4"
        self.source.write_bytes(b"test")
        self.store = MediaGraphStore(root / "graphs")
        self.scene = [{"startMs": 0, "endMs": 500, "status": "sampled",
                       "statuses": {"tesseract": "ok", "nanodet": "ok"}}]
        self.key = self.publish()

    def publish(self):
        """Bind a controlled coverage declaration to immutable one-millisecond observations."""
        nodes = []
        for stamp in (1, 50, 100, 200, 250):
            nodes.append(dict(id=str(stamp), kind="text_observation", startMs=stamp, endMs=stamp + 1,
                              label="Новая вкладка", data={"box": [0, .1, .4, .3]}))
        graph = dict(nodes=nodes, edges=[], coverage={"scene": self.scene})
        return self.store.publish(identify(self.source), {"kind": "video", "durationMs": 1000},
                                  graph, "ru", {})["snapshotId"]

    def test_time_filter_precedes_limit(self):
        """Keep both boundary and cursor semantics independent of the total number of hits."""
        first = find_evidence(self.store, self.key, "новая", 100, 250, limit=1)
        self.assertEqual(first["matches"][0]["timeMs"], 100)
        second = find_evidence(self.store, self.key, "новая", 100, 250, limit=1, after=first["nextAfter"])
        self.assertEqual([m["id"] for m in second["matches"]], ["200"])
        self.assertIsNone(second["nextAfter"])
        self.assertEqual(first["matches"][0]["frame"]["arguments"], {"node_id": "100", "snapshot_id": self.key})

    def test_gaps_and_failures(self):
        """A partial detector, missing declaration, and sampled miss have distinct evidence."""
        for start, end, status, gap in [(0, 500, "not_in_samples", 0), (400, 600, "insufficient_coverage", 100),
                                         (500, 1000, "insufficient_coverage", 500)]:
            result = find_evidence(self.store, self.key, "другое", start, end)
            self.assertEqual((result["status"], result["coverage"]["unknownMs"]), (status, gap))
            self.assertFalse(result["absenceProven"])
        self.scene[0]["statuses"]["nanodet"] = "partial"
        failed = find_evidence(self.store, self.publish(), "другое", 0, 500, "objects")
        self.assertEqual(failed["status"], "insufficient_coverage")
        self.scene[0]["statuses"] = {}
        self.assertEqual(find_evidence(self.store, self.publish(), "другое", 0, 500)["status"],
                         "insufficient_coverage")

    def test_clipped_window_requires_an_observation_inside_it(self):
        """The parent window count cannot be assigned to an arbitrary subset."""
        self.scene[0]["samples"] = 5
        key = self.publish()
        for left, right in [(300, 450), (101, 200), (0, 1)]:
            result = find_evidence(self.store, key, "другое", left, right)
            self.assertEqual(result["status"], "insufficient_coverage")
        seen = find_evidence(self.store, key, "другое", 100, 200)
        self.assertEqual(seen["status"], "not_in_samples")

    def test_zero_or_unknown_object_frames(self):
        """Success of the model alone cannot prove that it checked any frames."""
        self.scene[0]["samples"] = 5
        for count in (0, None, 2):
            self.scene[0]["objectFrames"] = count
            key = self.publish()
            result = find_evidence(self.store, key, "стол", 0, 500, layer="objects")
            self.assertEqual(result["status"], "not_in_samples" if count else "insufficient_coverage")
            part = find_evidence(self.store, key, "стол", 0, 300, layer="objects")
            self.assertEqual(part["status"], "insufficient_coverage")

    def test_changed_source(self):
        """Frozen text stays readable without returning a link to a replaced original."""
        self.source.write_bytes(b"new clip")
        result = find_evidence(self.store, self.key, "вкладка", 0, 500)
        self.assertEqual(result["sourceStatus"], "signature-changed")
        self.assertEqual(result["status"], "observed")
        self.assertNotIn("frame", result["matches"][0])
        self.assertNotIn(str(self.source), str(result))

    def test_untrusted_parameters(self):
        """Reject oversized input and invalid cursors at the contract boundary."""
        for options in [dict(query=""), dict(query="a"*301), dict(limit=13), dict(after=-1),
                        dict(start_ms=True), dict(end_ms=1001), dict(layer="raw")]:
            values = dict(query="вкладка", start_ms=0, end_ms=500)
            with self.assertRaises(ValueError):
                find_evidence(self.store, self.key, **{**values, **options})
