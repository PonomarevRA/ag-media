"""Exercise the shared video history using isolated local snapshots and independent clients."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest import TestCase

from voice_studio.graph.media_graph_store import MediaGraphStore, identify
from voice_studio.graph.video_history import DATABASE, history_partition, recall, record


class VideoHistoryTests(TestCase):
    def setUp(self):
        """Create an immutable three-second snapshot with no external media dependencies."""
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.clip = root / "clip.mov"
        self.clip.write_bytes(b"first original")
        self.store = MediaGraphStore(root / "graphs")
        self.snapshot = self.publish(self.clip)

    def publish(self, path, kind="video"):
        """Use the real publication path so every snapshot has an independent ID."""
        return self.store.publish(identify(path), {"kind": kind, "durationMs": 3000},
                                  {"nodes": [], "edges": []}, "ru", {})["snapshotId"]

    def note(self, revision, kind="request", role="user", **updates):
        """Build one explicitly selected summary with a deterministic retry key."""
        return {"request_id": f"message-{revision}", "expected_revision": revision, "important": True,
                "kind": kind, "role": role, "source": f"{role}/thread/42", "text": "Keep title intact.", **updates}

    def add(self, *args, **kwargs):
        """Record one event in the common workspace, returning only its graph ID."""
        return record(self.store, self.snapshot, "edit", self.note(*args, **kwargs))["event_id"]

    def read(self, start=0, end=3000, **options):
        """Reopen a separate client to rule out process-local context."""
        return recall(MediaGraphStore(self.store.root), self.snapshot, "edit", start, end, **options)

    def test_shared_graph_keeps_rejected_cut_and_accepted_replacement(self):
        """An explicit correction redirects the next agent while preserving the original mistake."""
        graph_file = self.store.root / f"{self.snapshot}.sqlite"
        original = graph_file.read_bytes()
        question = self.add(0, start_ms=100, end_ms=1300)
        proposal = self.add(1, "scene_proposal", "agent", text="Split title.", boundaries_ms=[350],
                            target_id=question)
        rejection = self.add(2, "rejection", text="Title still displayed.", target_id=proposal)
        replacement = self.add(3, "scene_proposal", "agent", text="Wait for transition.",
                               source="agent-B", boundaries_ms=[890, 1150], target_id=rejection)
        accepted = self.add(4, "acceptance", target_id=replacement)
        outcome = self.add(5, "outcome", "agent", text="Three scenes.", target_id=accepted)

        history = self.read(1299, 1300)
        self.assertEqual(history["revision"], 6)
        self.assertFalse(history["truncated"])
        by_id = {event["event_id"]: event for event in history["events"]}
        self.assertEqual(by_id[proposal]["status"], "rejected")
        self.assertEqual(by_id[proposal]["boundaries_ms"], [350])
        self.assertEqual(by_id[replacement]["status"], "accepted")
        self.assertEqual(by_id[replacement]["source"], "agent-B")
        self.assertEqual(by_id[replacement]["boundaries_ms"], [890, 1150])
        self.assertEqual(by_id[rejection]["text"], "Title still displayed.")
        self.assertEqual(by_id[rejection]["role"], "user")
        self.assertEqual(by_id[outcome]["status"], "reported")
        self.assertEqual(by_id[outcome]["end_ms"], 1300)
        self.assertFalse(any(item["needs_review"] for item in by_id.values()))
        self.assertCountEqual(
            [(e["source"], e["relation"], e["target"]) for e in history["edges"]],
            [(proposal, "replies_to", question), (rejection, "rejects", proposal),
             (replacement, "replies_to", rejection), (accepted, "accepts", replacement),
             (outcome, "replies_to", accepted)],
        )
        self.assertEqual(self.read(0, 100)["events"], [])
        self.assertEqual(self.read(1300, 3000)["events"], [])
        self.assertEqual(self.read(0, 100)["revision"], 6)
        self.assertEqual(graph_file.read_bytes(), original)
        self.assertEqual(len(self.store.list()["snapshots"]), 1)

    def test_rejected_agent_correction_never_overrides_user_guidance(self):
        """Only an accepted correction closes the original request."""
        question = self.add(0)
        first = self.add(1, "correction", "agent", target_id=question, boundaries_ms=[500])
        self.add(2, "rejection", target_id=first)
        with self.assertRaises(ValueError):
            self.add(3, "acceptance", target_id=first)
        pending = self.add(3, "correction", "agent", target_id=question, boundaries_ms=[800])
        statuses = {e["event_id"]: e["status"] for e in self.read()["events"]}
        self.assertEqual((statuses[question], statuses[first], statuses[pending]),
                         ("active", "rejected", "proposed"))
        self.add(4, "acceptance", target_id=pending)
        statuses = {e["event_id"]: e["status"] for e in self.read()["events"]}
        self.assertEqual((statuses[question], statuses[pending]), ("superseded", "accepted"))

    def test_outdated_correction_cannot_overwrite_later_user_fix(self):
        """Stale pending decisions fail atomically even with an up-to-date revision."""
        initial = self.add(0)
        old = self.add(1, "correction", "agent", target_id=initial)
        new = self.add(2, "correction", target_id=initial, text="Allow one cut.")
        with self.assertRaises(ValueError):
            self.add(3, "acceptance", target_id=old)
        history = self.read()
        self.assertEqual(history["revision"], 3)
        self.assertEqual([e["event_id"] for e in history["events"] if e["status"] == "active"], [new])
        by_id = {item["event_id"]: item for item in history["events"]}
        self.assertEqual(by_id[old]["status"], "superseded")
        self.assertIn({"source": new, "relation": "corrects", "target": initial}, history["edges"])

    def test_accepting_one_agent_correction_closes_competing_suggestions(self):
        """Separate proposed alternatives are siblings. The winner alone becomes authoritative."""
        question = self.add(0)
        first = self.add(1, "correction", "agent", target_id=question, boundaries_ms=[800])
        with self.assertRaises(ValueError):
            self.add(2, "correction", "agent", target_id=first, boundaries_ms=[900])
        second = self.add(2, "correction", "agent", target_id=question, boundaries_ms=[900])
        self.add(3, "acceptance", target_id=second)
        statuses = {e["event_id"]: e["status"] for e in self.read()["events"]}
        self.assertEqual((statuses[question], statuses[first], statuses[second]),
                         ("superseded", "superseded", "accepted"))
        with self.assertRaises(ValueError):
            self.add(4, "acceptance", target_id=first)

    def test_user_cannot_fork_pending_correction(self):
        """An explicit user replacement also invalidates the competing branch."""
        initial = self.add(0)
        first = self.add(1, "correction", "agent", target_id=initial, boundaries_ms=[500])
        second = self.add(2, "correction", "agent", target_id=initial, boundaries_ms=[800])
        with self.assertRaisesRegex(ValueError, "original event"):
            self.add(3, "correction", target_id=first, boundaries_ms=[900])
        winner = self.add(3, "correction", target_id=initial, boundaries_ms=[900])
        with self.assertRaises(ValueError):
            self.add(4, "acceptance", target_id=second)
        active = [x['event_id'] for x in self.read()['events'] if x['status'] == 'active']
        self.assertEqual(active, [winner])

    def test_project_notes_preserve_workspace_history_and_isolate_targets(self):
        """
        Reuse a request id in three independent journals. Neither targets nor versions cross over.
        """
        shortest, _ = history_partition(("a", "f"*64), "b")
        self.assertGreater(len(shortest), 128)
        with self.assertRaises(ValueError):
            record(self.store, self.snapshot, shortest, self.note(0))
        shared = self.add(0)
        first = record(self.store, self.snapshot, "edit", self.note(0), project="A")
        other = record(self.store, self.snapshot, "edit", self.note(0), project="B")
        self.assertEqual(len({first["event_id"], other["event_id"], shared}), 3)
        self.assertEqual([row["event_id"] for row in self.read()["events"]], [shared])
        for name, receipt in (("A", first), ("B", other)):
            response = self.read(project=name)
            self.assertEqual((response["project"], response["revision"]), (name, 1))
            self.assertEqual([row["event_id"] for row in response["events"]], [receipt["event_id"]])
            with self.assertRaisesRegex(ValueError, "Unknown target_id"):
                record(self.store, self.snapshot, "edit", self.note(1, "correction", target_id=shared),
                       project=name)

    def test_retry_replays_original_commit_even_after_other_writes(self):
        """Reusing one request key with different content must not silently discard changes."""
        first = self.add(0)
        self.add(1)
        retry = dict(reversed(list(self.note(0).items())))
        result = record(self.store, self.snapshot, "edit", retry)
        self.assertEqual(result, {"revision": 1, "event_id": first, "replayed": True})
        with self.assertRaisesRegex(ValueError, "request_id conflict"):
            self.add(0, text="Different message.")
        with self.assertRaisesRegex(ValueError, "revision_conflict"):
            self.add(0, request_id="new-key")
        self.assertEqual(self.read()["revision"], 2)

    def test_two_simultaneous_first_writers_have_one_winner(self):
        """Separate connections must observe the same CAS fence, including during schema creation."""
        start = Barrier(2, timeout=5)

        def attempt(key):
            """Submit an independent request against the empty stream."""
            start.wait()
            try:
                return self.add(0, request_id=key)
            except ValueError as exc:
                return str(exc)

        with ThreadPoolExecutor(max_workers=2) as pool:
            replies = list(pool.map(attempt, ("A", "B")))
        history = self.read()
        self.assertEqual(history["revision"], 1)
        self.assertIn(history["events"][0]["event_id"], replies)
        self.assertEqual(sum("revision_conflict" in result for result in replies), 1)

    def test_workspace_hash_and_snapshot_fences(self):
        """Workspace and byte changes isolate streams. New analysis of identical bytes needs review."""
        earlier = self.add(0)
        other_clip = self.clip.with_name("other.mov")
        other_clip.write_bytes(b"other original")
        other_video = self.publish(other_clip)
        for snapshot, workspace in ((self.snapshot, "other"), (other_video, "edit")):
            history = recall(self.store, snapshot, workspace, 0, 3000)
            self.assertEqual((history["revision"], history["events"]), (0, []))
            with self.assertRaisesRegex(ValueError, "target_id"):
                record(self.store, snapshot, workspace, self.note(0, "correction", target_id=earlier))
            self.assertEqual(record(self.store, snapshot, workspace, self.note(0))["revision"], 1)
        duplicate = self.clip.with_name("copy.mov")
        duplicate.write_bytes(self.clip.read_bytes())
        newer = self.publish(duplicate)
        history = recall(self.store, newer, "edit", 0, 3000)
        self.assertEqual(history["revision"], 1)
        previous, = history["events"]
        self.assertEqual(previous["event_id"], earlier)
        self.assertEqual(previous["snapshot_id"], self.snapshot)
        self.assertEqual(previous["status"], "needs_review")
        self.assertTrue(previous["needs_review"])
        self.assertEqual(previous["prior_status"], "active")
        with self.assertRaisesRegex(ValueError, "target_id"):
            record(self.store, newer, "edit", self.note(1, "correction", target_id=earlier))
        with self.assertRaisesRegex(ValueError, "request_id conflict"):
            record(self.store, newer, "edit", self.note(0))
        record(self.store, newer, "edit", self.note(1))
        self.assertFalse(recall(self.store, newer, "edit", 0, 3000, 1)["events"][0]["needs_review"])

    def test_changed_original_and_missing_file_require_review(self):
        """Historical evidence survives a moved original but cannot authorize a fresh write."""
        self.add(0)
        self.clip.write_bytes(b"other original")
        self.assertEqual(self.read()["source_status"], "signature-changed")
        self.assertTrue(self.read()["events"][0]["needs_review"])
        with self.assertRaises(ValueError):
            self.add(1)
        self.clip.rename(self.clip.with_name("moved.mov"))
        self.assertEqual(self.read()["source_status"], "unavailable")
        with self.assertRaises(ValueError):
            self.add(1)

    def test_bounded_recall_reserves_space_for_prior_mistakes(self):
        """Later unconfirmed proposals must not crowd out decisions and rejected work."""
        request = self.add(0)
        failed = self.add(1, "scene_proposal", "agent", boundaries_ms=[400])
        self.add(2, "rejection", target_id=failed)
        for revision in range(3, 10):
            self.add(revision, "scene_proposal", "agent", boundaries_ms=[revision * 100])
        page = self.read(limit=2)
        self.assertTrue(page["truncated"])
        self.assertEqual([e["event_id"] for e in page["events"]], [request, failed])
        self.assertEqual(page, self.read(limit=2))

    def test_invalid_requests_and_empty_reads_create_no_database(self):
        """Reject unmarked input, excess fields, malformed clocks, invalid cuts and false authority."""
        self.assertEqual(self.read()["events"], [])
        for updates in ({"important": False}, {"important": 1}, {"expected_revision": True},
                        {"transcript": "full conversation"}, {"role": "system"}, {"source": " "},
                        {"role": "agent"}, {"kind": "acceptance", "role": "agent", "target_id": "0" * 32},
                        {"text": "x" * 601}, {"kind": "correction"}, {"kind": "scene_proposal"},
                        {"start_ms": 1}, {"start_ms": 0, "end_ms": 3001},
                        {"start_ms": True, "end_ms": 10}, {"start_ms": 0, "end_ms": 0}):
            with self.subTest(fields=updates), self.assertRaises(ValueError):
                record(self.store, self.snapshot, "edit", {**self.note(0), **updates})
        for start, end, limit in ((True, 2, 3), (0, 3001, 1), (1, 1, 1), (0, 1, 41), (0, 1, False)):
            with self.assertRaises(ValueError):
                self.read(start, end, limit=limit)
        with self.assertRaises(ValueError):
            record(self.store, self.publish(self.clip, "audio"), "edit", self.note(0))
        with self.assertRaises(ValueError):
            record(self.store, self.snapshot, "  ", self.note(0))
        self.assertFalse((self.store.root / DATABASE).exists())

    def test_scene_cuts_and_replies_obey_target_interval(self):
        """No cut may be duplicated, reordered, non-integral, or placed on either endpoint."""
        question = self.add(0, start_ms=100, end_ms=2000)
        for cuts in ([], [True], [100], [2000], [800, 800], [600, 500], [100.5], list(range(101, 230))):
            with self.subTest(cuts=cuts), self.assertRaises(ValueError):
                self.add(1, "scene_proposal", "agent", target_id=question, boundaries_ms=cuts)
        with self.assertRaises(ValueError):
            self.add(1, "outcome", "agent", target_id=question, start_ms=0, end_ms=400)
        with self.assertRaises(ValueError):
            self.add(1, "correction", target_id=question, start_ms=101, end_ms=2000)
        self.assertEqual(self.read()["revision"], 1)
