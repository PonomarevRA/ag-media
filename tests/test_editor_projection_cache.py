"""Check materialized editor pages against the original transaction reducer."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import patch

from tests.test_editor_ledger import LedgerCase
from voice_studio.graph import editor_context as editor, editor_ledger as ledger, editor_projection_cache as cache
from voice_studio.graph.video_history import record


class ProjectionCacheTests(LedgerCase):
    def setUp(self):
        """
        Create several pages of independently editable fields and a replacement.
        """
        super().setUp()
        for revision in range(16):
            self.change(revision, object_id=f"clip-{revision}", field="text", value="x"*80)
        self.change(16, object_id="clip-0", field="text", value="updated")

    def page(self, **options):
        """
        Keep the first page small enough to exercise a real continuation every time.
        """
        return editor.context(self.store, self.scope, 1024, **options)

    def test_all_pages_and_restarts_match_the_uncached_reducer(self):
        """
        Page reads under a fixed key need a single reduction, even when the caller edits a reply.
        """
        with ledger.transaction(self.store) as db:
            expected = editor.projection(db, self.draft)
        with patch.object(editor, "_state", wraps=editor._state) as reduce:
            page = self.page()
            cursor = page["next"]
            self.assertIsNotNone(cursor)
            self.assertEqual(page["decisions"][0]["value"], "updated")
            page["decisions"][0]["value"] = "forged"
            page["problems"].append("invented")
            actual = []
            page = self.page()
            self.assertEqual(page["problems"], [])
            while True:
                actual.extend(page["decisions"])
                if page["next"] is None:
                    break
                page = self.page(cursor=page["next"])
            self.assertEqual((actual, page["version"]), (expected["decisions"], expected["version"]))
            self.assertEqual(reduce.call_count, 1)
            reopened = type(self.store)(self.store.root)
            self.assertEqual(editor.context(reopened, self.scope, 1024, cursor), self.page(cursor=cursor))
            self.assertEqual(reduce.call_count, 2)
        for option in (dict(project="other"), dict(workspace="other"), dict(draft="other")):
            with self.assertRaisesRegex(ValueError, "stale"):
                editor.context(self.store, dict(self.scope, **option), 1024, cursor)

    def test_proposal_pages_do_not_leak_mutation_or_outlive_changes(self):
        """
        The queue shares the pinned reducer but never a mutable result or a stale cursor.
        """
        for revision in range(17, 27):
            self.change(revision, "propose", object_id="film", field="end", value=str(revision))
        with patch.object(editor, "_state", wraps=editor._state) as reduce:
            first = editor.proposals(self.store, self.scope, 1024)
            first["proposals"][0]["value"] = "tampered"
            self.assertEqual(editor.proposals(self.store, self.scope)["proposals"][0]["value"], "17")
            self.assertTrue(self.page()["incomplete"])
            self.assertEqual(reduce.call_count, 1)
            self.change(27, "reject", target=first["proposals"][0]["event_id"])
            with self.assertRaisesRegex(ValueError, "stale"):
                editor.proposals(self.store, self.scope, cursor=first["proposals_next"])
            self.assertEqual(reduce.call_count, 2)

    def test_history_and_plan_revisions_invalidate_existing_pages(self):
        """
        Invalidate cursors even when no editorial event was appended.
        """
        cursor = self.page()["next"]
        note = dict(kind="request", role="user", source="fixture", important=True, text="note",
                    request_id="one", expected_revision=0)
        record(self.store, self.snapshot, "room", note, project="other")
        self.assertTrue(self.page(cursor=cursor)["decisions"])
        record(self.store, self.snapshot, "room", note, project=self.scope["project"])
        with self.assertRaisesRegex(ValueError, "stale"):
            self.page(cursor=cursor)
        current = self.page()
        self.assertIn("unreviewed_legacy", current["problems"])
        with ledger.transaction(self.store, write=True) as db:
            db.execute("CREATE TABLE editor_checks(scope TEXT, seq INTEGER)")
            db.execute("INSERT INTO editor_checks VALUES(?,1)", (self.draft.key,))
        with self.assertRaisesRegex(ValueError, "stale"):
            self.page(cursor=current["next"])

    def test_a_slow_reader_cannot_override_a_newer_commit(self):
        """
        Hold an old reduction just after commit, then publish it later than the newer state.
        """
        ready, release = Event(), Event()
        original = cache.remember

        def delay_old(store, key, state):
            """
            Leave the history transaction before waiting, so the other connection can write.
            """
            if state["revision"] == 17:
                ready.set()
                if not release.wait(5):
                    raise TimeoutError("Concurrent writer did not finish")
            original(store, key, state)

        with patch.object(cache, "remember", side_effect=delay_old), ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(self.page)
            try:
                self.assertTrue(ready.wait(5))
                self.change(17, object_id="clip-0", field="text", value="later")
                current = self.page()
            finally:
                release.set()
            older = pending.result(timeout=5)
        self.assertEqual((older["revision"], current["revision"]), (17, 18))
        self.assertEqual(self.page()["decisions"][0]["value"], "later")
        with self.assertRaisesRegex(ValueError, "stale"):
            self.page(cursor=older["next"])

    def test_eviction_and_oversized_projection_preserve_every_field(self):
        """
        Losing a cached projection may cause recomputation but must never truncate the result.
        """
        with patch.object(cache, "MAX_ENTRIES", 1), patch.object(editor, "_state", wraps=editor._state) as reduce:
            first = self.page()
            self.change(17, object_id="clip-0", field="text", value="later")
            self.page()
            self.assertEqual(reduce.call_count, 2)
            self.assertEqual(len(cache._STORES[self.store]), 1)
        reopened = type(self.store)(self.store.root)
        with patch.object(cache, "MAX_BYTES", 1):
            uncached = editor.context(reopened, self.scope, 1024)
            self.assertEqual(self.page(), uncached)
            self.assertEqual(uncached["total"], first["total"])
            self.assertNotIn(reopened, cache._STORES)
