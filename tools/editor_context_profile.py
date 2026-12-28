"""Compare complete synthetic decision streams on a trusted checkout or an archived baseline."""

import argparse
import asyncio
from contextlib import contextmanager
from hashlib import sha256
from itertools import count
import json
from pathlib import Path
import resource
import statistics
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch
from uuid import UUID


def rss(who):
    """
    Normalize process high-water marks to bytes. Run each variant in a fresh process.
    """
    peak = resource.getrusage(who).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def fixture(root, clips, covering):
    """
    Build deterministic IDs so complete page fingerprints compare across isolated runs.

    Zero clips selects the separate 800 replacements control. The optional covering
    index exists only in the scratch database and its write overhead is measured.
    """
    from voice_studio.graph import editor_ledger as ledger, media_graph_store as graph

    source = root / "source"
    source.write_bytes(b"editor-profile")
    store = graph.MediaGraphStore(root / "graphs")
    with patch.object(graph, "uuid4", return_value=UUID(int=1)):
        snapshot = store.publish(graph.identify(source), dict(kind="video", durationMs=15000),
                                 dict(nodes=[], edges=[]), "en", {})
    scope = dict(snapshot_id=snapshot["snapshotId"], workspace="test", project="profile",
                 draft="cut", duration_ms=15000)
    draft = ledger.resolve(store, **scope)
    with ledger.transaction(store, write=True) as db:
        if covering:
            db.execute("""CREATE INDEX projection_inputs ON editor_events(
                scope,revision,event_id,action,snapshot,duration,object_id,field,
                value,target,legacy_revision,original)""")
        plan = db.execute("""EXPLAIN QUERY PLAN SELECT revision,event_id,action,snapshot,duration,
            object_id,field,value,target,legacy_revision,original FROM editor_events
            WHERE scope=? ORDER BY revision""", (draft.key,)).fetchone()[3]
    sequence = count(2)
    writes = []
    with patch.object(ledger, "uuid4", side_effect=lambda: UUID(int=next(sequence))):
        for rev in range(clips * 2 if clips else 800):
            key = f"clip{rev // 2:03}" if clips else "clip000"
            field = "end" if clips and rev % 2 else "text"
            change = dict(action="set", object_id=key, field=field, value=f"{rev:080}",
                          expected_revision=rev, request_id=str(rev))
            start = perf_counter()
            ledger.append(store, draft, change, trusted=True)
            writes.append((perf_counter() - start) * 1000)
    stats = dict(events=len(writes), writes_ms=sum(writes), median_write_ms=statistics.median(writes),
                 database_bytes=(store.root / ledger.DATABASE).stat().st_size, query_plan=plan)
    return store, scope, stats


@contextmanager
def count_rows():
    """
    Count rows returned by history SQL separately from timing. Exclude media manifest SQL.
    """
    import sqlite3
    from voice_studio.graph import editor_ledger as ledger

    counters = {"projection_rows": 0, "history_sql_rows": 0}
    original = ledger.transaction

    def counted(cursor, values):
        """
        Distinguish event reduction from revision, identity and schema lookups.
        """
        counters["history_sql_rows"] += 1
        if len(values) > 2 and cursor.description[2][0] == "action":
            counters["projection_rows"] += 1
        return sqlite3.Row(cursor, values)

    @contextmanager
    def instrumented(*args, **kwargs):
        """
        Keep the original transaction and only replace its result row factory.
        """
        with original(*args, **kwargs) as db:
            db.row_factory = counted
            yield db

    with patch.object(ledger, "transaction", instrumented):
        yield counters


async def walk(call, budget, clips):
    """
    Check full response bytes and order, count all pages and fingerprint every field.
    """
    digest = sha256()
    cursor = None
    pages = used = text = fields = 0
    while True:
        page = await call(budget, cursor)
        payload = json.dumps(page, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
        digest.update(payload)
        pages += 1
        used += len(payload)
        text += len(page["text"].encode())
        if page["retry"] or len(payload) > budget:
            raise AssertionError("Invalid budget or stalled stream")
        for row in page["decisions"]:
            expected = fields + 1 if clips else 800
            if row["revision"] != expected or row["value"] != f"{expected-1:080}":
                raise AssertionError("Different decision or order")
            fields += 1
        cursor = page["next"]
        if cursor is None:
            break
    if fields != (clips * 2 if clips else 1) or not page["version"]:
        raise AssertionError("Incomplete stream")
    return dict(pages=pages, bytes=used, text_bytes=text, digest=digest.hexdigest())


async def series(call, budget, args, expected):
    """
    Measure the first complete read and all warm repeats in one client session.
    """
    times = []
    for _ in range(args.rounds + 1):
        start = perf_counter()
        result = await walk(call, budget, args.clips)
        times.append((perf_counter() - start) * 1000)
        if result != expected:
            raise AssertionError("Page stream differs from direct cold read")
    return dict(first_ms=times[0], warm_ms=times[1:], median_ms=statistics.median(times[1:]))


async def profile(root, args):
    """
    Compare the direct reader and a real stdio client on the same disposable history.
    """
    from voice_studio.graph import editor_context as editor

    store, scope, report = fixture(root, args.clips, args.covering)

    async def direct(budget, cursor):
        """
        Invoke the same synchronous reader as the tool, with no transport.
        """
        return editor.context(store, scope, budget, cursor)

    with count_rows() as counts:
        expected = await walk(direct, args.budget, args.clips)
    store = type(store)(store.root)
    report.update(expected, **counts, budget=args.budget, clips=args.clips)
    report["direct"] = await series(direct, args.budget, args, expected)
    report["direct"]["rss_bytes"] = rss(resource.RUSAGE_SELF)

    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    config = StdioServerParameters(command=sys.executable, cwd=args.source,
        args=["-B", str(args.source / "voice_mcp.py"), "--graph-root", str(store.root),
              "--studio-data", str(root / "data"), "--output", str(root / "out")])
    async with stdio_client(config) as channels, ClientSession(*channels) as client:
        await client.initialize()

        async def remote(budget, cursor):
            """
            Read and decode one real JSON-RPC tool response, excluding server startup.
            """
            reply = await client.call_tool("media_decision_context", dict(scope=scope, budget=budget, cursor=cursor))
            if reply.isError:
                raise ValueError(reply.content[0].text)
            return json.loads(reply.content[0].text)

        report["rpc"] = await series(remote, args.budget, args, expected)
    report["rpc"]["server_rss_bytes"] = rss(resource.RUSAGE_CHILDREN)
    return report


def main():
    """
    Run one workload in a fresh interpreter. Use a trusted source path for both processes.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--clips", choices=(0, 40, 400), type=int, required=True)
    parser.add_argument("--budget", choices=(1024, 8192), type=int, required=True)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--covering", action="store_true")
    args = parser.parse_args()
    args.source = args.source.resolve(strict=True)
    if args.rounds < 1 or not (args.source / "voice_mcp.py").is_file():
        parser.error("Expected a Studio source tree and at least one warm read")
    sys.path.insert(0, str(args.source))
    with TemporaryDirectory() as folder:
        print(json.dumps(asyncio.run(profile(Path(folder), args))))


if __name__ == "__main__":
    main()
