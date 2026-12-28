"""Expose source-pinned evidence and directed editorial links to Studio clients."""

from pydantic import StrictInt

from voice_studio.graph import agent_trace, editor_ledger
from voice_studio.graph.agent_occurrence import occurrence_reference, rebind_occurrence


def register_trace_tools(mcp, store, read_lane):
    """
    Register scoped graph queries and atomic link publication on the Studio graph lane.
    """
    @mcp.tool()
    @read_lane.offload
    def media_occurrence_reference(scope: dict, node_id: str) -> dict:
        """
        Pin one timed node in scope {snapshot_id,workspace,project,draft,duration_ms}.
        """
        draft = editor_ledger.resolve(store, **scope)
        return occurrence_reference(store, draft.key, draft.snapshot, node_id)

    @mcp.tool()
    @read_lane.offload
    def media_occurrence_rebind(scope: dict, reference: dict) -> dict:
        """
        Compare a saved reference to the target scope. Only exact or rebound is usable.
        """
        draft = editor_ledger.resolve(store, **scope)
        return rebind_occurrence(store, draft.key, draft.snapshot, reference)

    @mcp.tool()
    @read_lane.offload
    def media_trace_links(scope: dict) -> dict:
        """
        Read all links and four expected revisions together for media_trace_bind.

        Preserve unrelated links. Reconcile stale links with current decisions and clip_ids.
        Null clip_ids means no plan. An empty list means clip identity is unavailable.
        """
        return agent_trace.current_links(store, editor_ledger.resolve(store, **scope))

    @mcp.tool()
    @read_lane.offload
    def media_trace_bind(scope: dict, links: list[dict], expected_revision: StrictInt,
                         expected_editor_revision: StrictInt = 0, expected_legacy_revision: StrictInt = 0,
                         expected_plan_revision: StrictInt = 0) -> dict:
        """
        Replace all links. Copy all four expected_* fields from media_trace_links(scope).

        Omitted revisions mean zero. Only plan revision zero permits caller-defined clips.
        [] clears links. On conflict, read media_trace_links again and reconcile changes.

        Each link has id, source, relation, target. Endpoints use kind and id (claim,
        clip, proposal or decision ledger event) or kind=observation and reference.
        Directed relations are implements, accepts, motivated_by, derived_from,
        references, supported_by, contradicted_by, co_occurs and text_match.
        A caller assertion cannot grant approval.
        """
        draft = editor_ledger.resolve(store, **scope)
        return agent_trace.bind(store, draft, links, expected_revision,
                                expected_editor_revision=expected_editor_revision,
                                expected_legacy_revision=expected_legacy_revision,
                                expected_plan_revision=expected_plan_revision)

    @mcp.tool()
    @read_lane.offload
    def media_trace(scope: dict, origin: dict, relations: list[str] | None = None,
                    depth: StrictInt = 4, edge_budget: StrictInt = 100, limit: StrictInt = 30,
                    cursor: str | None = None) -> dict:
        """
        Read the bases of an exact media_trace_bind endpoint. Pass next as cursor.

        Keep all arguments unchanged. Caller claims and candidates do not establish facts.
        Check complete and coverage_gaps before interpreting an empty result.
        """
        return agent_trace.traverse(store, editor_ledger.resolve(store, **scope), origin,
                                    relations=relations, depth=depth, edge_budget=edge_budget,
                                    limit=limit, cursor=cursor)

    @mcp.tool()
    @read_lane.offload
    def media_impact(scope: dict, origin: dict, relations: list[str] | None = None,
                     depth: StrictInt = 4, edge_budget: StrictInt = 100, limit: StrictInt = 30,
                     cursor: str | None = None) -> dict:
        """
        Find dependents of a pinned endpoint. Candidate links are returned without expansion.

        Edges keep their original direction. Pass next as cursor with unchanged arguments.
        """
        return agent_trace.traverse(store, editor_ledger.resolve(store, **scope), origin,
                                    direction="impact", relations=relations, depth=depth,
                                    edge_budget=edge_budget, limit=limit, cursor=cursor)

    from voice_studio.graph.trace_batch import read_batch

    @mcp.tool()
    @read_lane.offload
    def media_trace_batch(scope: dict, queries: list[dict]) -> dict:
        """Read 1–16 independent paths in order. Supply origin plus optional trace or impact parameters.

        Per query direction defaults to trace. Batch limits are 4096 examined links and 512 output
        links. Continue individual pages through media_trace or media_impact with the same limits.
        """
        return read_batch(store, editor_ledger.resolve(store, **scope), queries)
