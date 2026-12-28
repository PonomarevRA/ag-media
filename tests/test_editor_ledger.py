"""Trusted editorial updates and untrusted proposals share a revision, never authority."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from voice_studio.graph.editor_ledger import append, current, legacy_revision, resolve, transaction
from voice_studio.graph.media_graph_store import MediaGraphStore, identify
from voice_studio.graph.video_history import record, recall


class LedgerCase(TestCase):
    def setUp(self):
        """Publish a ten-second reference used for a fifteen-second output."""
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        clip = Path(folder.name) / "original.mp4"
        clip.write_bytes(b"reference")
        self.store = MediaGraphStore(clip.parent / "graphs")
        self.snapshot = self.store.publish(identify(clip), {"kind": "video", "durationMs": 10000},
                                           {"nodes": [], "edges": []}, "en", {})["snapshotId"]
        self.scope = dict(snapshot_id=self.snapshot, workspace="room", project="route",
                          draft="preview", duration_ms=15000)
        self.draft = resolve(self.store, **self.scope)

    def change(self, rev, action="set", **values):
        """Use the local editor path for explicit decisions only."""
        payload = dict(action=action, request_id=str(rev), expected_revision=rev, **values)
        return append(self.store, self.draft, payload, trusted=True)

    def set_field(self, rev, field, value):
        return self.change(rev, field=field, value=value, object_id="film")


class LedgerTests(LedgerCase):
    def test_output_and_legacy_clocks(self):
        """Free text stays in the journal and cannot override output milliseconds."""
        record(self.store, self.snapshot, "room", dict(kind="scene_proposal", role="agent",
               important=True, source="test", text="old", request_id="one",
               expected_revision=0, boundaries_ms=[3000]))
        self.set_field(0, "cut2", 11000)
        with transaction(self.store) as db:
            self.assertEqual(current(db, self.draft, "film", "cut2")["value"], "11000")
            self.assertEqual(legacy_revision(db, self.draft), 1)
        self.assertEqual(recall(self.store, self.snapshot, "room", 0, 10000)["events"][0]["boundaries_ms"], [3000])
        for wrong in (True, 1000.0, 15000, -1):
            with self.assertRaises(ValueError):
                self.set_field(1, "cut2", wrong)

    def test_proposal_scope_retries_and_cancellation(self):
        payload = dict(action="propose", request_id="a", expected_revision=0, object_id="film",
                       field="transition", value="fade")
        proposed = append(self.store, self.draft, payload)
        approval = dict(action="accept", target=proposed["event_id"], request_id="b", expected_revision=1)
        with self.assertRaises(ValueError):
            append(self.store, self.draft, approval)
        with self.assertRaises(ValueError):
            append(self.store, self.draft, dict(payload, role="user"))
        for name in ("draft", "project", "workspace"):
            foreign = resolve(self.store, **{**self.scope, name: "other"})
            with self.assertRaisesRegex(ValueError, "Unknown target"):
                append(self.store, foreign, dict(approval, expected_revision=0), trusted=True)
        winner = append(self.store, self.draft, approval, trusted=True)
        self.assertTrue(append(self.store, self.draft, payload)["replayed"])
        with self.assertRaisesRegex(ValueError, "request_id"):
            append(self.store, self.draft, dict(payload, value="other"))
        self.change(2, "cancel", target=winner["event_id"])
        with self.assertRaises(ValueError):
            self.change(3, "accept", target=proposed["event_id"])

    def test_competing_proposals(self):
        one, two = [self.change(i, "propose", object_id="film", field="cut2", value=9000+i)
                    for i in range(2)]
        self.change(2, "accept", target=two["event_id"])
        with self.assertRaisesRegex(ValueError, "Outdated"):
            self.change(3, "accept", target=one["event_id"])
        self.change(3, "reject", target=one["event_id"])

    def test_two_writers(self):
        def attempt(name):
            payload = dict(action="propose", request_id=name, expected_revision=0,
                           object_id="film", field="text", value=name)
            try:
                return append(self.store, self.draft, payload)["revision"]
            except ValueError as exc:
                return str(exc)

        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertCountEqual(list(pool.map(attempt, ("a", "b"))), [1, "revision_conflict"])
