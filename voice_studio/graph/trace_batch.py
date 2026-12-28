"""Read related paths under one history snapshot. No data survives across calls."""

import json

from voice_studio.graph import agent_trace as trace, editor_ledger as ledger


def _requests(queries):
    """Check aggregate cost first, counting duplicates even if they later hit the cache."""
    if not isinstance(queries, list) or not 1 <= len(queries) <= 16:
        raise ValueError("Expected 1–16 graph queries")
    prepared = []
    edges = rows = 0
    defaults = dict(direction="trace", relations=None, depth=4, edge_budget=100, limit=30, cursor=None)
    for query in queries:
        if not isinstance(query, dict) or "origin" not in query or query.keys() - defaults.keys() - {"origin"}:
            raise ValueError("Invalid query fields")
        args = {**defaults, **query}
        trace._validate(args["direction"], args["relations"], args["depth"], args["edge_budget"], args["limit"])
        edges += args["edge_budget"]
        rows += args["limit"]
        prepared.append(args)
    if edges > 4096 or rows > 512:
        raise ValueError("Batch exceeds traversal or output budget")
    return prepared


def read_batch(store, draft, queries):
    """Reuse exact repeats within one transaction. Never reuse a resumable cursor."""
    requests = _requests(queries)
    meta = trace.snapshot_meta(store, draft)
    remaining = 1024 * 1024
    results, cache = [], {}
    hits = examined = 0
    with ledger.transaction(store) as db:
        for query in requests:
            key = json.dumps(query, sort_keys=True, allow_nan=False).encode()
            if key in cache:
                results.append(json.loads(cache[key]))
                hits += 1
                continue
            result = trace.read_pinned(store, db, draft, meta, **query)
            examined += result["page_examined"]
            results.append(result)
            if result["next"] is None and remaining > len(key) and query["cursor"] is None:
                encoded = json.dumps(result, separators=(",", ":")).encode()
                if len(key) + len(encoded) <= remaining:
                    cache[key] = encoded
                    remaining -= len(key) + len(encoded)
    return dict(results=results, hits=hits, examined=examined, cache_payload_bytes=1024*1024-remaining)
