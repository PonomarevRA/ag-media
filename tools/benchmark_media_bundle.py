"""Measure warm, in-process MCP video requests. No transport, model inference or network."""

import argparse
import asyncio
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns
import tracemalloc

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from voice_studio.mcp.voice_mcp import StudioClient, build_server


def interval(value):
    """Parse a saved snapshot, half-open ms window and focus into one request."""
    key, start, end, focus = value.split(":")
    return dict(snapshot_id=key, start_ms=int(start), end_ms=int(end), focus=[focus])


def fingerprint(items):
    """Compare every attachment and all metadata except the two measured durations."""
    metadata = json.loads(items[0].text)
    del metadata["elapsedMs"]
    del metadata["evidence"]["timingMs"]["retrieval"]
    digest = sha256(json.dumps(metadata, sort_keys=True).encode())
    for item in items[1:]:
        digest.update(item.type.encode())
        digest.update(item.mimeType.encode())
        digest.update(sha256(item.data.encode("ascii")).digest())
    return digest.hexdigest()


async def measure(server, requests, repeat):
    """Warm each clip, rotate the first clip per round, trace allocations separately."""
    peaks = []
    references = []
    timings = [[] for _ in requests]
    for request in requests:
        references.append(fingerprint(await server.call_tool("media_evidence_bundle", request)))
    for turn in range(repeat + 1):
        for offset in range(len(requests)):
            index = (turn + offset) % len(requests)
            if turn == repeat:
                tracemalloc.start()
            try:
                start = perf_counter_ns()
                items = await server.call_tool("media_evidence_bundle", requests[index])
                elapsed = (perf_counter_ns() - start) / 1e6
                if turn == repeat:
                    peaks.append(tracemalloc.get_traced_memory()[1])
                else:
                    timings[index].append(round(elapsed, 3))
            finally:
                if turn == repeat:
                    tracemalloc.stop()
            if fingerprint(items) != references[index]:
                raise RuntimeError(f"Unstable output for interval {index}")
            del items
    medians = [round(median(row), 3) for row in timings]
    return dict(medianMs=medians, sumMedianMs=round(sum(medians), 3), maxPythonPeakBytes=max(peaks),
                hashes=references, timesMs=timings)


def main():
    """Report warm latency and peak Python allocation for a fixed media budget."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-root", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=5, choices=range(1, 101))
    parser.add_argument("--max-side", type=int, default=768)
    parser.add_argument("--frames-only", action="store_true")
    parser.add_argument("windows", type=interval, nargs="+", metavar="ID:START:END:FOCUS")
    args = parser.parse_args()
    for request in args.windows:
        request.update(max_side=args.max_side, frame_count=4, include_audio=not args.frames_only)
    with TemporaryDirectory() as folder:
        root = Path(folder)
        server = build_server(StudioClient(1, root / "out"), studio_root=root, graph_root=args.graph_root)
        result = asyncio.run(measure(server, args.windows, args.repeat))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
