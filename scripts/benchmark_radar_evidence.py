"""Compare one compact Media Graph tool with conventional calls over actual MCP stdio."""
import asyncio
import json
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from test_media_graph_mcp import MediaGraphMcpTests


def size(data):
    """Use consistent UTF-8 serialization, excluding transport and the common PNG payload."""
    return len(json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode())


async def measure(tests, session, arguments):
    """Compare unmodified tools and compact reads without fetching an image unless requested."""
    key, query = arguments["snapshot_id"], arguments["query"]
    start = perf_counter()
    matches, _ = await tests.graph_call(session, "search", snapshot_id=key, query=query, kind="text_observation")
    brief, _ = await tests.graph_call(session, "interval", snapshot_id=key, start_ms=arguments["start_ms"],
                                      end_ms=arguments["end_ms"], frames=False, wire="compact")
    old = [matches, brief]
    ids = []
    for node in matches["nodes"]:
        if arguments["start_ms"] <= node["startMs"] < arguments["end_ms"]:
            ids.append(node["id"])
            detail, _ = await tests.graph_call(session, "node", snapshot_id=key, node_id=node["id"])
            old.append(detail)
    mid = perf_counter()
    hit, _ = await tests.graph_call(session, "evidence", **arguments)
    elapsed = perf_counter() - mid
    assert ids == [item["id"] for item in hit["matches"]]
    assert not hit["absenceProven"]
    for item in hit["matches"]:
        frame, parts = await tests.graph_call(session, "frame", **item["frame"]["arguments"])
        assert frame["snapshotId"] == key and frame["timeMs"] == item["timeMs"]
        assert item["box"] == [.1, .1, .3, .2] and parts[0].mimeType == "image/png"
    return {"status": hit["status"], "matches": len(ids), "calls": [len(old), 1],
            "bytes": [sum(map(size, old)), size(hit)], "ms": [1000 * (mid-start), 1000 * elapsed]}


async def main():
    """One positive, one sampled miss and one unobserved window on the same immutable snapshot."""
    tests = MediaGraphMcpTests()
    cases = [("Example sign", 0, 500, "observed"), ("unseen", 0, 500, "not_in_samples"),
             ("Example sign", 500, 1000, "insufficient_coverage")]
    with TemporaryDirectory() as folder:
        root = Path(folder)
        source, report = tests.write_fixture(root)
        doc = json.loads(report.read_text())
        doc["coverage"] = {"scene": [{"startMs": 0, "endMs": 500, "status": "sampled",
                                      "samples": 1, "statuses": {"tesseract": "ok"}}]}
        report.write_text(json.dumps(doc))
        async with tests.connect(root) as client:
            key = await tests.build(client, source, report)
            rows = []
            for _ in range(5):
                for phrase, start, end, status in cases:
                    row = await measure(tests, client, dict(snapshot_id=key, query=phrase, start_ms=start, end_ms=end))
                    assert row["status"] == status, row
                    rows.append(row)
    result = dict(rows=rows, median_ms=[median(r["ms"][i] for r in rows) for i in range(2)],
                  total_bytes=[sum(r["bytes"][i] for r in rows) for i in range(2)])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
