"""Compare incremental proof reuse against full validation and exercise publication failures."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest import TestCase
from unittest.mock import patch

from tests import test_agent_trace as fixture
from voice_studio.graph import agent_trace as trace, editor_ledger as ledger, trace_links, trace_rebuild


class RebuildTests(TestCase):
    def setUp(self):
        """
        Use a confirmed edit and independent claims on a real temporary SQLite graph.
        """
        case = fixture.TraceTests()
        case.setUp()
        self.addCleanup(case.doCleanups)
        self.case = case
        self.store, self.draft = case.store, case.draft
        self.links = case.route + [
            fixture.link(str(i), dict(kind="claim", id=str(i)), "supported_by", case.first)
            for i in range(32)]
        self.assertEqual(self.case.bind(self.links, 0)["mode"], "full")

    def compare(self, links, prior, editor=2):
        """
        Check every fact, status, reference, edge multiplicity and index against a clean rebuild.
        """
        result = trace.bind(self.store, self.draft, links, prior, expected_editor_revision=editor)
        with ledger.transaction(self.store) as db:
            expected = [trace_links._validated(self.store, db, self.draft, item) for item in links]
            actual = list(trace.links_at(db, self.draft, result["revision"]))
            self.assertEqual(actual, expected)
            self.assertEqual(Counter(trace_rebuild.canonical(x) for x in actual),
                             Counter(trace_rebuild.canonical(x) for x in expected))
            root = trace_links.version(db, self.draft)["root"]
            self.assertEqual(trace_rebuild.readback(db, root),
                             trace_rebuild.materialize(expected, trace_links.key))
        return result

    def test_add_replace_delete_split_and_reorder(self):
        """
        Preserve distinct parallel links, including a split with a removed original.
        """
        add = self.links + [dict(self.links[-1], id="parallel")]
        replace = add[:-1] + [dict(add[-1], relation="contradicted_by")]
        delete = replace[:-2]
        split = delete[:-1] + [dict(delete[-1], id=part) for part in ("left", "right")]
        for prior, links in enumerate([add, replace, delete, split, split[::-1]], 1):
            result = self.compare(links, prior)
            self.assertEqual((result["revision"], result["mode"]), (prior + 1, "incremental"))
            self.assertGreater(result["reused"], 0)

    def test_old_and_new_dependency_closures(self):
        """
        Changing an edge's owner invalidates both dependent paths but no text-only neighbor.
        """
        a, b = (dict(kind="claim", id=n) for n in ("a", "b"))
        other = dict(kind="clip", id="other")
        old = self.links + [fixture.link("move", a, "supported_by", self.case.first),
                            fixture.link("a-anchor", a, "supported_by", self.case.first),
                            fixture.link("b-anchor", b, "supported_by", self.case.first),
                            fixture.link("was", self.case.clip, "motivated_by", a),
                            fixture.link("now", other, "motivated_by", b),
                            fixture.link("lead", a, "text_match", self.case.first)]
        self.case.bind(old, 1)
        changed = [dict(item, source=b) if item["id"] == "move" else item for item in old]
        with patch.object(trace_links, "_validated", wraps=trace_links._validated) as validate:
            result = self.case.bind(changed, 2)
        self.assertEqual(result["mode"], "incremental")
        self.assertEqual({call.args[-1]["id"] for call in validate.call_args_list},
                         {"move", "was", "now", "edit", "a-anchor", "b-anchor"})

    def test_removed_grounding_is_not_replaced_by_a_text_match(self):
        """
        A deleted proof leaves its dependent chain incomplete despite an identical text hit.
        """
        changed = [dict(row, relation="text_match") if row["id"] == "first" else row
                   for row in self.links]
        self.assertEqual(self.compare(changed, 1)["reason"], "incomplete_path")

    def test_fallback_wide_partial_and_unverified(self):
        """
        Fall back for wide and incomplete proofs or damage to the persisted degree index.
        """
        wide = [dict(item, id="changed-" + item["id"]) for item in self.links]
        self.assertEqual(self.compare(wide, 1)["reason"], "wide")
        partial = [*wide, fixture.link("gap", self.case.claim, "supported_by", self.case.second)]
        self.assertEqual(self.compare(partial, 2)["reason"], "coverage")
        with ledger.transaction(self.store, write=True) as db:
            root = trace_links.version(db, self.draft)["root"]
            db.execute("UPDATE trace_nodes SET incoming=incoming+1 WHERE root=?", (root,))
        self.assertEqual(self.compare(partial, 3)["reason"], "mismatch")

    def test_plan_producer_and_text_only_change(self):
        """
        Revalidate on producer and editor changes without opening a decoder or publishing media.
        """
        with patch.object(trace_rebuild, "PRODUCER", "other-provider"):
            self.assertEqual(self.compare(self.links, 1)["reason"], "inputs_changed")
            ledger.append(self.store, self.draft, dict(action="set", expected_revision=2, request_id="title",
                          object_id="film", field="text", value="new"), trusted=True)
            with patch.object(self.store, "publish", side_effect=AssertionError("media republished")):
                self.assertEqual(self.compare(self.links, 2, editor=3)["reason"], "versions_changed")
        self.assertEqual(len(self.store.list()["snapshots"]), 1)

    def test_checked_publication_and_rollback(self):
        """
        A verification mismatch retries from scratch. A later interruption rolls back atomically.
        """
        original = trace_rebuild.readback
        seen = []

        def mismatch(db, root):
            """
            Simulate a failed first verification of a new unpublished root.
            """
            seen.append(root)
            return ([], []) if len(seen) == 2 else original(db, root)

        with patch.object(trace_rebuild, "readback", side_effect=mismatch):
            result = self.case.bind(self.links[:-1], 1)
            self.assertEqual((result["mode"], result["reason"]), ("full", "verification_failed"))
        with patch.object(trace_links, "_stage", return_value=False), self.assertRaises(ValueError):
            self.case.bind(self.links, 2)
        with patch.object(trace_rebuild, "checksum", side_effect=[None, RuntimeError("interrupted")]):
            with self.assertRaises(RuntimeError):
                self.case.bind(self.links, 2)
        with ledger.transaction(self.store) as db:
            self.assertEqual(trace.revision(db, self.draft), 2)
            self.assertEqual(db.execute("SELECT count(*) FROM trace_versions").fetchone()[0], 2)
            interrupted = trace.links_at(db, self.draft, 2)
            self.assertEqual(next(interrupted)["id"], "edit")
            interrupted.close()
        self.assertEqual(self.compare(self.links[:-1], 2)["mode"], "unchanged")

    def test_two_writers_one_reader(self):
        """
        Readers see only a committed revision. Two CAS writers cannot both publish.
        """
        staged, release = Event(), Event()
        original = trace_links._stage

        def pause(*args):
            """
            Hold the first transaction after staging rows but before making the root visible.
            """
            result = original(*args)
            staged.set()
            if not release.wait(4):
                raise TimeoutError("Reader did not release writer")
            return result

        with patch.object(trace_links, "_stage", side_effect=pause), ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(self.case.bind, self.links[:-1], 1)
            try:
                self.assertTrue(staged.wait(4))
                second = pool.submit(self.case.bind, [], 1)
                with ledger.transaction(self.store) as db:
                    self.assertEqual(trace.revision(db, self.draft), 1)
                    self.assertEqual(len(list(trace.links_at(db, self.draft, 1))), len(self.links))
            finally:
                release.set()
            self.assertEqual(first.result(timeout=5)["revision"], 2)
            with self.assertRaisesRegex(ValueError, "conflict"):
                second.result(timeout=5)
