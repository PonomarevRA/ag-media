"""Acceptance checks for scoped trace and impact reads, including the real Studio MCP path."""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from mcp.server.fastmcp import FastMCP
from voice_studio.graph import agent_trace as trace, editor_ledger as ledger
from voice_studio.graph.agent_occurrence import occurrence_reference
from voice_studio.graph.editor_context import context
from voice_studio.graph.editor_validation import validate_edit
from voice_studio.graph.media_graph_store import MediaGraphStore, identify
from voice_studio.graph.video_history import record
from voice_studio.mcp.media_graph_mcp import register_media_graph_tools


def link(name, source, relation, target):
    """
    Describe one directed record using the public input contract.
    """
    return dict(id=name, source=source, relation=relation, target=target)


class TraceTests(TestCase):
    def setUp(self):
        """
        Seed repeated text on two visits, one outside measured coverage, and a real approval.
        """
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.store = MediaGraphStore(self.folder / "graphs")
        self.path = self.folder / "clip"
        self.path.write_bytes(b"fixture")
        self.scope = dict(snapshot_id=self.publish(), workspace="room", project="project",
                          draft="cut", duration_ms=15000)
        self.draft = ledger.resolve(self.store, **self.scope)
        self.first, self.second = self.observation("visit-a"), self.observation("visit-b")
        proposed = ledger.append(self.store, self.draft, dict(action="propose", expected_revision=0,
            request_id="p", object_id="film", field="cut2", value=11000))
        accepted = ledger.append(self.store, self.draft, dict(action="accept", expected_revision=1,
            request_id="a", target=proposed["event_id"]), trusted=True)
        self.decision = dict(kind="decision", id=accepted["event_id"])
        self.proposal = dict(kind="proposal", id=proposed["event_id"])
        self.clip = dict(kind="clip", id="opening")
        self.claim = dict(kind="claim", id="visible-control")
        self.route = [link("edit", self.clip, "implements", self.decision),
                      link("approve", self.decision, "accepts", self.proposal),
                      link("basis", self.proposal, "motivated_by", self.claim),
                      link("first", self.claim, "supported_by", self.first)]

    def publish(self):
        """
        Reanalyze unchanged source bytes under a fresh snapshot ID without a model.
        """
        nodes = [dict(id="visit-" + name, kind="text_observation", startMs=t, endMs=t + 1,
                      label="private", data={}) for name, t in (("a", 100), ("b", 800))]
        coverage = dict(scene=[dict(startMs=0, endMs=500, status="ok")])
        graph = dict(nodes=nodes, edges=[], coverage=coverage)
        return self.store.publish(identify(self.path), dict(kind="video", durationMs=1000),
                                  graph, "en", {})["snapshotId"]

    def observation(self, node):
        """
        Create a qualified observation endpoint for the selected visit.
        """
        ref = occurrence_reference(self.store, self.draft.key, self.draft.snapshot, node)
        return dict(kind="observation", reference=ref)

    def bind(self, links, revision, *, plan=0):
        """
        Publish against the proposal and acceptance seeded by setUp and an explicit plan.
        """
        return trace.bind(self.store, self.draft, links, revision,
                          expected_editor_revision=2, expected_plan_revision=plan)

    def read(self, origin, **options):
        """
        Query the test draft using the same entry point as MCP.
        """
        return trace.traverse(self.store, self.draft, origin, **options)

    def test_same_technique_keeps_visits_separate_until_explicit_grouping(self):
        """A gap at visit-b must not contaminate a different clip with the same label."""
        from voice_studio.graph.production_map import production_view

        asset = dict(id="own", kind="video", permitted=True, sha256="f"*64, duration_ms=15000)
        clips = []
        for name, start, t in (("a", 0, 100), ("b", 7500, 800)):
            clips.append(dict(track="video", start_ms=start, end_ms=start + 7500, asset_id="own",
                              asset_start_ms=start, asset_end_ms=start + 7500,
                              reference=dict(start_ms=t, end_ms=t+20, node_ids=["visit-" + name])))
        meta = dict(scope=self.scope, version=context(self.store, self.scope)["version"], clip_ids=["a", "b"])
        package = dict(plan=dict(duration_ms=15000, assets=[asset], clips=clips), editorial=meta,
                       techniques={"a": "contrast", "b": "contrast"})
        view = production_view(self.store, self.draft.snapshot, package)
        self.bind(view["suggested_links"], 0)
        self.store = MediaGraphStore(self.folder / "graphs")
        a = dict(kind="clip", id="a")
        first = self.read(a)
        self.assertTrue(first["complete"], first["coverage_gaps"])
        self.assertEqual(first["edges"][-1]["target"], self.first)
        self.assertEqual(len(first["edges"]), 2)
        reverse = self.read(self.first, direction="impact")
        self.assertEqual([edge["source"] for edge in reverse["edges"] if edge["relation"] == "motivated_by"], [a])
        self.assertFalse(self.read(dict(kind="clip", id="b"))["complete"])

        clips.reverse()
        meta["clip_ids"].reverse()
        package["techniques"]["a"] = "renamed"
        moved = production_view(self.store, self.draft.snapshot, package)
        self.assertEqual(view["scenes"][0]["claim_id"], moved["scenes"][1]["claim_id"])
        self.assertNotEqual(view["scenes"][0]["claim_id"], view["scenes"][1]["claim_id"])
        package["techniques"] = {key: {"label": "contrast", "group": "theme"} for key in ("a", "b")}
        grouped = production_view(self.store, self.draft.snapshot, package)
        self.bind(grouped["suggested_links"], 1)
        self.assertEqual(grouped["scenes"][0]["claim_id"], grouped["scenes"][1]["claim_id"])
        self.assertEqual(len(self.read(a)["edges"]), 3)
        self.assertFalse(self.read(a)["complete"])
        self.bind(self.route, 2)
        self.assertTrue(self.read(self.claim)["complete"])

    def test_forward_reverse_and_candidates(self):
        """
        Confirm only the proposal acceptance and keep temporal and text leads out of impact.
        """
        other = dict(kind="claim", id="possible-click")
        extra = [link("same-time", other, "co_occurs", self.first),
                 link("same-text", other, "text_match", self.first),
                 link("candidate", self.decision, "motivated_by", other)]
        self.bind(self.route + extra, 0)
        path = self.read(self.decision)
        self.assertTrue(path["complete"])
        self.assertNotIn("private", str(path))
        statuses = {e["id"]: e["status"] for e in path["edges"]}
        self.assertEqual(statuses["first"], "caller_claim")
        self.assertEqual(statuses["approve"], "confirmed_intent")
        self.assertEqual(statuses["same-time"], "candidate")
        self.assertEqual(statuses["same-text"], "candidate")
        result = self.read(self.first, direction="impact")
        self.assertEqual([e["id"] for e in result["edges"]],
                         ["first", "same-time", "same-text", "basis", "approve", "edit"])
        self.assertEqual(result["edges"][-1]["source"], self.clip)
        self.assertEqual(result["examined"], 6)

    def test_cycles_parallel_links_and_limits(self):
        """
        Count all examined edges, including filtered, parallel and cycle-closing rows.
        """
        other = dict(kind="claim", id="hypothesis")
        extras = [link("other", self.claim, "derived_from", other),
                  link("back", other, "derived_from", self.claim),
                  link("parallel", self.claim, "supported_by", self.first),
                  link("counter", self.claim, "contradicted_by", self.first)]
        self.bind(self.route + extras, 0)
        full = self.read(self.clip, depth=9)
        self.assertEqual(full["examined"], 8)
        self.assertTrue(full["complete"])
        self.assertEqual(self.read(self.clip, depth=2)["stop"], "depth")
        limited = self.read(self.claim, relations=["derived_from"], edge_budget=3)
        self.assertEqual((limited["examined"], limited["stop"]), (3, "edge_budget"))
        self.assertEqual([e["id"] for e in limited["edges"]], ["other"])
        self.assertFalse(limited["complete"])
        for size in range(1, 9):
            cursor, edges, charged = None, [], 0
            for _ in range(8):
                page = self.read(self.clip, cursor=cursor, limit=size, depth=9, edge_budget=8)
                charged += page["page_examined"]
                edges.extend(page["edges"])
                cursor = page["next"]
                if not cursor:
                    break
            self.assertTrue(page["complete"])
            self.assertEqual((edges, charged), (full["edges"], 8))

    def test_gap_and_absence(self):
        """
        Separate an unpublished graph, an empty version and a repeated visit in a gap.
        """
        self.assertEqual(self.read(self.first, direction="impact")["stop"], "unpublished")
        self.bind(self.route, 0)
        gap = self.read(self.second, direction="impact")
        self.assertEqual((gap["edges"], gap["coverage_gaps"]), ([], ["scene"]))
        self.assertEqual(gap["stop"], "incomplete_coverage")
        self.assertFalse(gap["complete"])
        self.bind([], 1)
        empty = self.read(self.first, direction="impact")
        self.assertTrue(empty["complete"])
        self.assertEqual(empty["edges"], [])
        with ledger.transaction(self.store) as db:
            self.assertEqual(trace.revision(db, self.draft), 2)
            self.assertEqual(len(list(trace.links_at(db, self.draft, 1))), 4)
            self.assertEqual(list(trace.links_at(db, self.draft, 2)), [])

    def test_cursor_pins_versions_and_query(self):
        """
        A valid cursor cannot cross a scope, revision, snapshot or request change.
        """
        self.bind(self.route, 0)
        page = self.read(self.clip, limit=1)
        self.assertEqual(page["stop"], "page")
        args = dict(cursor=page["next"], limit=1)
        self.assertEqual(self.read(self.clip, **args)["edges"][0]["id"], "approve")
        for delta in [dict(depth=2), dict(direction="impact"), dict(relations=["implements"]),
                      dict(cursor="wrong"), dict(limit=2), dict(edge_budget=10)]:
            with self.assertRaises(ValueError):
                self.read(self.clip, **{**args, **delta})
        with self.assertRaises(ValueError):
            self.read(self.decision, **args)
        for delta in [dict(draft="x"), dict(project="x"), dict(workspace="x"),
                      dict(duration_ms=20000), dict(snapshot_id=self.publish())]:
            foreign = ledger.resolve(self.store, **{**self.scope, **delta})
            with self.assertRaises(ValueError):
                trace.traverse(self.store, foreign, self.clip, **args)
            with ledger.transaction(self.store) as db:
                revision = ledger.revision(db, foreign)
            with self.assertRaises(ValueError):
                trace.bind(self.store, foreign, self.route, 0, expected_editor_revision=revision)
        same = self.bind(self.route, 1)
        self.assertEqual(same["revision"], 1)
        self.assertEqual(self.read(self.clip, **args)["edges"][0]["id"], "approve")
        changed = [*self.route, link("extra", self.decision, "references", self.first)]
        self.bind(changed, 1)
        with self.assertRaises(ValueError):
            self.read(self.clip, **args)
        new = self.read(self.clip, limit=1)
        ledger.append(self.store, self.draft, dict(action="cancel", target=self.decision["id"],
                      request_id="cancel", expected_revision=2), trusted=True)
        with self.assertRaises(ValueError):
            self.read(self.clip, cursor=new["next"], limit=1)
        self.assertEqual(self.read(self.clip)["stop"], "stale")
        with self.assertRaisesRegex(ValueError, "Historical decision"):
            trace.bind(self.store, self.draft, self.route, 2, expected_editor_revision=3)

    def test_validate_write_and_rollback(self):
        """
        Forbid forged status, invalid endpoints, duplicate IDs and conflicting publication.
        """
        self.bind(self.route, 0)
        with self.assertRaises(ValueError):
            self.bind([], 0)
        new = dict(self.route[-1], id="test")
        spoof = dict(self.first, reference=dict(self.first["reference"], startMs=800))
        for bad in [self.route[-1], dict(new, status="confirmed_intent"), dict(new, target=spoof),
                    dict(new, source=self.first, target=self.claim), dict(new, relation="caused")]:
            with self.assertRaises(ValueError):
                self.bind(self.route + [bad], 1)
        self.assertEqual(self.read(self.clip)["revision"], 1)

    def checkpoint(self, opening):
        """
        Publish a passing plan with a stable opening ID, or no clip IDs for older clients.
        """
        asset = dict(id="own", kind="video", permitted=True, sha256="f"*64, duration_ms=15000)
        clips = []
        for start, end in [(0, 4000), (4000, 11000), (11000, 15000)]:
            clips.append(dict(track="video", start_ms=start, end_ms=end, asset_id="own",
                              asset_start_ms=start, asset_end_ms=end,
                              reference=dict(start_ms=50, end_ms=200, node_ids=["visit-a"])))
        plan = dict(duration_ms=15000, assets=[asset], clips=clips)
        options = dict(scope=self.scope, version=context(self.store, self.scope)["version"],
                       checkpoint=True)
        if opening:
            options["clip_ids"] = [opening, "middle", "end"]
        result = validate_edit(self.store, self.draft.snapshot, plan, options)
        return result["checkpoint"]["plan_revision"]

    def test_plan_checkpoint_invalidates_page_and_links(self):
        """
        Changing only the checked plan invalidates the cursor and demands a new publication.
        """
        self.bind(self.route, 0)
        page = self.read(self.clip, limit=1)
        self.assertEqual(self.checkpoint("new-opening"), 1)
        with self.assertRaises(ValueError):
            self.read(self.clip, limit=1, cursor=page["next"])
        self.assertEqual(self.read(self.clip)["stop"], "stale")
        updated = dict(self.clip, id="new-opening")
        self.bind([dict(self.route[0], source=updated), *self.route[1:]], 1, plan=1)
        self.assertEqual(self.read(updated)["plan_revision"], 1)
        with self.assertRaises(ValueError):
            self.read(updated, limit=1, cursor=page["next"])

    def test_delayed_bind_and_reconciliation_after_restart(self):
        """
        A second client replaces the plan without changing the link revision.

        The first client must recover the full set, even disconnected and parallel links,
        and reconcile it with the new clip IDs before retrying.
        """
        self.checkpoint("opening")
        other = dict(kind="claim", id="independent")
        links = self.route + [link("other", other, "supported_by", self.first),
                              link("parallel", other, "supported_by", self.first)]
        self.bind(links, 0, plan=1)
        previous = trace.current_links(self.store, self.draft)
        self.assertFalse(previous["stale"])
        self.assertEqual(previous["links"], links)
        self.assertEqual(self.checkpoint("new-opening"), 2)

        restarted = MediaGraphStore(self.store.root)
        draft = ledger.resolve(restarted, **self.scope)
        with self.assertRaisesRegex(ValueError, "conflict.*media_trace_links"):
            self.bind(previous["links"], 1, plan=1)
        with self.assertRaisesRegex(ValueError, "conflict"):
            self.bind([], 1, plan=1)
        with self.assertRaisesRegex(ValueError, "conflict"):
            trace.bind(restarted, draft, links, 1)
        with self.assertRaisesRegex(ValueError, "Clip.*checked plan"):
            self.bind(links, 1, plan=2)
        old = self.read(self.clip)
        self.assertEqual((old["revision"], old["complete"], old["edges"]), (1, False, []))

        state = trace.current_links(restarted, draft)
        self.assertEqual(state, dict(previous, stale=True, expected_plan_revision=2,
                                     clip_ids=["new-opening", "middle", "end"]))
        updated = dict(kind="clip", id=state["clip_ids"][0])
        state["links"][0]["source"] = updated
        expected = {name: value for name, value in state.items() if name.startswith("expected_")}
        result = trace.bind(restarted, draft, state["links"], **expected)
        self.assertEqual(result["revision"], 2)
        replay = trace.bind(restarted, draft, state["links"], **expected)
        self.assertEqual((replay["revision"], replay["mode"]), (2, "unchanged"))
        with self.assertRaisesRegex(ValueError, "conflict"):
            trace.bind(restarted, draft, state["links"][::-1], **expected)
        self.assertEqual(trace.current_links(self.store, self.draft)["links"], state["links"])
        with self.assertRaisesRegex(ValueError, "Unknown claim or clip"):
            self.read(self.clip)
        path = self.read(updated)
        self.assertTrue(path["complete"])
        self.assertEqual([edge["status"] for edge in path["edges"]],
                         ["caller_claim", "confirmed_intent", "caller_claim", "caller_claim"])

    def test_revision_guards_before_first_plan(self):
        """
        Reject late editor and history writes independently, including a delayed first bind.
        """
        before = trace.current_links(self.store, self.draft)
        self.assertEqual(before, dict(links=[], expected_revision=0, expected_editor_revision=2,
                                     expected_legacy_revision=0, expected_plan_revision=0,
                                     stale=False, clip_ids=None))
        ledger.append(self.store, self.draft, dict(action="propose", object_id="film", field="end",
                      value="finale", expected_revision=2, request_id="next"))
        with self.assertRaisesRegex(ValueError, "conflict"):
            self.bind(self.route, 0)
        trace.bind(self.store, self.draft, self.route, 0, expected_editor_revision=3)
        record(self.store, self.draft.snapshot, "room", dict(kind="scene_proposal", role="agent",
               important=True, source="test", text="old", request_id="one",
               expected_revision=0, boundaries_ms=[400]))
        with self.assertRaisesRegex(ValueError, "conflict"):
            trace.bind(self.store, self.draft, [], 1, expected_editor_revision=3)
        state = trace.current_links(self.store, self.draft)
        self.assertEqual((state["stale"], state["expected_revision"], state["expected_legacy_revision"]),
                         (True, 1, 1))
        trace.bind(self.store, self.draft, self.route, 1, expected_editor_revision=3,
                   expected_legacy_revision=1, expected_plan_revision=0)
        self.assertTrue(self.read(self.clip)["complete"])

    def test_old_checkpoint_and_unchecked_root(self):
        """
        An old publication with a matching plan number provides no clip membership proof.
        """
        self.checkpoint("opening")
        self.bind(self.route, 0, plan=1)
        with ledger.transaction(self.store, write=True) as db:
            db.execute("DROP TABLE editor_check_clips")
            db.execute("ALTER TABLE trace_versions DROP COLUMN clips_checked")
        self.assertEqual(self.read(self.clip)["stop"], "stale")
        self.assertEqual(trace.current_links(self.store, self.draft)["clip_ids"], [])
        with self.assertRaisesRegex(ValueError, "clip_ids"):
            self.bind(self.route, 1, plan=1)
        self.assertEqual(self.checkpoint(None), 2)
        with self.assertRaisesRegex(ValueError, "clip_ids"):
            self.bind(self.route, 1, plan=2)
        self.assertEqual(self.checkpoint("opening"), 3)
        self.assertEqual(self.bind(self.route, 1, plan=3)["revision"], 2)
        self.assertTrue(self.read(self.clip)["complete"])

    def test_clip_membership_is_local_to_snapshot_and_duration(self):
        """
        Do not borrow a same-named clip from an older analysis or another output clock.
        """
        self.checkpoint("opening")
        edge = link("claim", self.clip, "motivated_by", self.claim)
        for change in [dict(snapshot_id=self.publish()), dict(duration_ms=13000)]:
            draft = ledger.resolve(self.store, **dict(self.scope, **change))
            with self.assertRaisesRegex(ValueError, "clip_ids"):
                trace.bind(self.store, draft, [edge], 0, expected_editor_revision=2, expected_plan_revision=1)
        fresh = ledger.resolve(self.store, **dict(self.scope, project="unplanned"))
        self.assertEqual(trace.bind(self.store, fresh, [edge], 0)["revision"], 1)
        self.assertTrue(trace.traverse(self.store, fresh, self.clip)["complete"])

    def test_measured_and_unknown_layers(self):
        """
        Complete scene sampling cannot certify speech overlaps or unknown extension kinds.
        """
        for status in ("partial", "ok"):
            nodes = [dict(id=kind, kind=kind, startMs=50, endMs=80, data={}, label="unused")
                     for kind in ("overlap", "unknown_mod_kind")]
            coverage = dict(scene=[dict(startMs=0, endMs=100, status="ok")],
                            speech=[dict(startMs=0, endMs=100, status=status)])
            snapshot = self.store.publish(identify(self.path), dict(kind="video", durationMs=1000),
                                          dict(nodes=nodes, edges=[], coverage=coverage), "en", {})
            self.draft = ledger.resolve(self.store, **dict(self.scope, snapshot_id=snapshot["snapshotId"]))
            self.bind([], 0)
            speech = self.read(self.observation("overlap"), direction="impact")
            self.assertEqual(speech["complete"], status == "ok")
            self.assertEqual(speech["coverage_gaps"], [] if status == "ok" else ["speech"])
            unknown = self.read(self.observation("unknown_mod_kind"), direction="impact")
            self.assertEqual(unknown["stop"], "incomplete_coverage")
            self.assertEqual(unknown["coverage_gaps"], ["unknown_layer"])

    def test_unversioned_root_is_auditable_but_stale(self):
        """
        Migrate a pre-checkpoint trace schema without inventing a historical revision.
        """
        self.bind(self.route, 0)
        with ledger.transaction(self.store, write=True) as db:
            db.execute("ALTER TABLE trace_versions DROP COLUMN plan")
        self.assertEqual(self.read(self.clip)["stop"], "stale")
        self.bind(self.route, 1)
        self.assertTrue(self.read(self.clip)["complete"])
        with ledger.transaction(self.store) as db:
            self.assertEqual(len(list(trace.links_at(db, self.draft, 1))), 4)

    def test_replaced_source_after_resolution(self):
        """
        Never reuse a cached available flag across a file replacement.
        """
        self.bind(self.route, 0)
        self.path.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.read(self.clip)
        with self.assertRaises(ValueError):
            self.bind([], 1)

    def test_fastmcp_round_trip(self):
        """
        Dispatch graph reads and publication through Studio's registered SDK handlers and real lane.
        """
        server = FastMCP("trace")
        for resource in register_media_graph_tools(server, self.store.root, self.folder):
            self.addCleanup(resource.close)

        async def call(name, **args):
            """
            Return FastMCP's structured tool output in this draft.
            """
            result = await server.call_tool(name, {"scope": self.scope, **args})
            if isinstance(result, tuple):
                return result[1]
            return json.loads(next(block.text for block in result if block.type == "text"))

        async def run():
            """
            Exercise the reference, explicit comparison and both query directions.
            """
            ref = await call("media_occurrence_reference", node_id="visit-a")
            self.assertEqual(ref, self.first["reference"])
            self.assertEqual((await call("media_occurrence_rebind", reference=ref))["status"], "exact")
            state = await call("media_trace_links")
            self.assertEqual((state["links"], state["clip_ids"], state["stale"]), ([], None, False))
            expected = {key: value for key, value in state.items() if key.startswith("expected_")}
            with self.assertRaisesRegex(Exception, "media_trace_links"):
                await call("media_trace_bind", links=self.route, expected_revision=0)
            bound = await call("media_trace_bind", links=self.route, **expected)
            self.assertEqual((await call("media_trace_links"))["links"], self.route)
            self.assertEqual(bound["count"], 4)
            forward = await call("media_trace", origin=self.clip)
            backward = await call("media_impact", origin=self.first)
            batch = await call("media_trace_batch", queries=[{"origin": self.clip},
                               {"origin": self.first, "direction": "impact"}, {"origin": self.clip}])
            self.assertEqual(batch["results"], [forward, backward, forward])
            self.assertEqual(batch["hits"], 1)
            self.assertEqual(forward["edges"][-1]["target"], self.first)
            self.assertEqual(backward["edges"][-1]["source"], self.clip)
            self.checkpoint("new-opening")
            stale = dict(expected, expected_revision=1)
            with self.assertRaisesRegex(Exception, "conflict.*media_trace_links"):
                await call("media_trace_bind", links=self.route, **stale)
            current = await call("media_trace_links")
            self.assertTrue(current["stale"])
            expected = {key: value for key, value in current.items() if key.startswith("expected_")}
            with self.assertRaisesRegex(Exception, "checked plan"):
                await call("media_trace_bind", links=self.route, **expected)
            current["links"][0]["source"]["id"] = "new-opening"
            for mode in ("full", "unchanged"):
                result = await call("media_trace_bind", links=current["links"], **expected)
                self.assertEqual((result["revision"], result["mode"]), (2, mode))

        asyncio.run(run())

    def test_batch_preserves_partial_reads_and_limits(self):
        """Do not collapse distinct evidence, share mutable answers or ignore incomplete paths."""
        from voice_studio.graph.trace_batch import read_batch

        self.bind(self.route, 0)
        one = dict(origin=self.clip, edge_budget=2)
        result = read_batch(self.store, self.draft, [one, one])
        self.assertEqual(result["examined"], 2)
        self.assertEqual(result["hits"], 1)
        self.assertEqual(result["results"][0], self.read(**one))
        result["results"][0]["edges"].clear()
        self.assertEqual(len(result["results"][1]["edges"]), 2)
        limited = read_batch(self.store, self.draft, [dict(origin=self.clip, limit=1)]*2)
        self.assertEqual(limited["hits"], 0)
        for row in limited["results"]:
            self.assertEqual(row["stop"], "page")
            self.assertEqual(self.read(self.clip, limit=1, cursor=row["next"])["edges"][0]["id"], "approve")
        for bad in ([], [one]*17, [dict(origin=self.clip, edge_budget=3000)]*2, [dict(one, scope={})]):
            with self.assertRaises(ValueError):
                read_batch(self.store, self.draft, bad)
        ledger.append(self.store, self.draft, dict(action="propose", field="end", object_id="film",
                      expected_revision=2, request_id="changed", value="question"))
        self.assertEqual(read_batch(self.store, self.draft, [one])["results"][0]["stop"], "stale")
