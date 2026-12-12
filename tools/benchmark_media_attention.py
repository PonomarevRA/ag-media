"""Compare uniform and adaptive frame requests on pinned local graphs.

No source decoding or remote calls. Graph-derived targets are selection proxies,
not independent accuracy labels. Optional --labels JSON is an array of
{"snapshotId": "...", "atMs": 7880, "toleranceMs": 40} objects.
"""

import argparse
from heapq import heappop, heappush
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns
import tracemalloc

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from voice_studio.graph.media_attention import FOCUS, attention_map
from voice_studio.graph.media_graph_store import MediaGraphStore


def read_labels(path, snapshots, tolerance):
    """Validate independent timestamps and optional per-label symmetric tolerances."""
    result = {key: [] for key in snapshots}
    if not path:
        return result
    entries = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        raise ValueError("Expected a JSON array of labeled samples")
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Each label must be an object")
        key = entry.get("snapshotId")
        stamp = entry.get("atMs")
        radius = entry.get("toleranceMs", tolerance)
        if not isinstance(key, str) or key not in result:
            raise ValueError("Label snapshotId must be included in this run")
        if type(stamp) is not int or stamp < 0 or type(radius) is not int or not 0 <= radius <= 60000:
            raise ValueError("Expected non-negative integer atMs and toleranceMs in 0..60000")
        result[key].append((stamp, radius))
    return result


def targets(store, key, labels, tolerance):
    """Count distinct reference times, not repeated boxes at the same time."""
    proxy = {"ocr": set(), "briefTrack": set(), "transientFrame": set()}
    with store.database(key) as db:
        manifest = store.manifest(db)
        duration = manifest["durationMs"]
        if manifest["kind"] != "video" or duration <= 0 or any(stamp >= duration for stamp, _ in labels):
            raise ValueError("Expected a video and in-range timestamps")
        rows = db.execute("""
            SELECT kind,start_ms,end_ms,data FROM nodes
            WHERE kind IN ('text_observation','frame_change','object_track')
        """)
        for kind, start, end, raw in rows:
            if kind == "text_observation":
                proxy["ocr"].add(start)
            elif kind == "frame_change":
                recognition = json.loads(raw).get("recognition", {})
                if recognition.get("evidenceBasis") == "transient-frame":
                    proxy["transientFrame"].add(recognition["sampleTimeMs"])
            elif end - start <= 350:
                data = json.loads(raw)
                if data.get("sampleCount", 0) >= 2:
                    proxy["briefTrack"].add(data.get("representative", {}).get("timeMs", start))
    groups = {name: [(stamp, tolerance) for stamp in stamps] for name, stamps in proxy.items()}
    groups["labeled"] = labels
    return duration, groups


def count_hits(times, observations):
    """Match each timestamp and request at most once per group, earliest deadline first."""
    spans = sorted((stamp - radius, stamp + radius) for stamp, radius in observations)
    deadlines = []
    hits = index = 0
    for stamp in times:
        while index < len(spans) and spans[index][0] <= stamp:
            heappush(deadlines, spans[index][1])
            index += 1
        while deadlines and deadlines[0] < stamp:
            heappop(deadlines)
        if deadlines:
            heappop(deadlines)
            hits += 1
    return hits


def select(store, key, duration, args, adaptive):
    """Request equal budgets per window and prorate a partial tail, rounding up."""
    times = []
    for start in range(0, duration, args.window_ms):
        end = min(start + args.window_ms, duration)
        count = (args.frames * (end - start) + args.window_ms - 1) // args.window_ms
        if adaptive:
            plan = attention_map(store, key, start, end, count, args.focus)
            stamps = [sample["atMs"] for sample in plan["samples"]]
        else:
            stamps = [start + index * (end - start) // count for index in range(count)]
        if len(stamps) != count or sorted(set(stamps)) != stamps or stamps[0] < start or stamps[-1] >= end:
            raise RuntimeError("Selector violated the common frame budget or window")
        times.extend(stamps)
    return times


def measure(store, key, duration, args, groups, adaptive):
    """Time warm selection alone; measure traced Python peak in a separate pass."""
    reference = select(store, key, duration, args, adaptive)
    timings = []
    for _ in range(args.repeat):
        started = perf_counter_ns()
        times = select(store, key, duration, args, adaptive)
        timings.append(perf_counter_ns() - started)
        if times != reference:
            raise RuntimeError("Non-reproducible selection")
    tracemalloc.start()
    try:
        select(store, key, duration, args, adaptive)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return {"samples": len(reference), "medianMs": round(median(timings) / 1e6, 4), "peakPythonBytes": peak,
            "hits": {name: count_hits(reference, rows) for name, rows in groups.items()},
            **({"atMs": reference} if args.show_times else {})}


def aggregate(results):
    """Combine independent clips, summing medians and retaining the largest traced peak."""
    names = results[0]["targets"].keys()
    totals = {"targets": {name: sum(row["targets"][name] for row in results) for name in names}}
    for mode in ("uniform", "adaptive"):
        totals[mode] = {
            "samples": sum(row[mode]["samples"] for row in results),
            "sumMedianMs": round(sum(row[mode]["medianMs"] for row in results), 4),
            "maxPeakPythonBytes": max(row[mode]["peakPythonBytes"] for row in results),
            "hits": {name: sum(row[mode]["hits"][name] for row in results) for name in names},
        }
    return totals


def main():
    """Print reproducible A/C evidence without source paths, labels or detector text."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-root", type=Path, required=True)
    parser.add_argument("--window-ms", type=int, default=10000)
    parser.add_argument("--frames", type=int, default=4)
    parser.add_argument("--focus", choices=sorted(FOCUS), action="append")
    parser.add_argument("--tolerance-ms", type=int, default=80)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--show-times", action="store_true")
    parser.add_argument("--labels", type=Path)
    parser.add_argument("snapshots", nargs="+")
    args = parser.parse_args()
    if not 1 <= args.frames <= min(32, args.window_ms) or args.window_ms > 60000:
        parser.error("Expected 1–32 frames in a window from frames to 60000 ms")
    if not 1 <= args.repeat <= 100 or not 0 <= args.tolerance_ms <= 60000:
        parser.error("Expected 1–100 repeats and tolerance 0–60000 ms")
    if len(set(args.snapshots)) != len(args.snapshots):
        parser.error("Duplicate snapshot ID")
    store = MediaGraphStore(args.graph_root)
    results = []
    try:
        labels = read_labels(args.labels, args.snapshots, args.tolerance_ms)
        for key in args.snapshots:
            duration, groups = targets(store, key, labels[key], args.tolerance_ms)
            results.append({"snapshotId": key, "durationMs": duration,
                            "targets": {name: len(rows) for name, rows in groups.items()},
                            "uniform": measure(store, key, duration, args, groups, False),
                            "adaptive": measure(store, key, duration, args, groups, True)})
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps({"windowMs": args.window_ms, "frames": args.frames, "focus": args.focus or [],
                      "toleranceMs": args.tolerance_ms, "repeat": args.repeat,
                      "scope": "A/C requested times only; graph proxies are not independent accuracy labels. "
                               "One-to-one matches per group. No decoding, model inference, RSS, or API cost.",
                      "totals": aggregate(results), "results": results}, indent=2))


if __name__ == "__main__":
    main()
