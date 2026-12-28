"""Paired, offline query cost and equivalence check for short and long histories."""

import json
import math
from pathlib import Path
import resource
import statistics
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns, process_time_ns

from tools.trace_rebuild_profile import fixture
from voice_studio.graph import agent_trace, editor_ledger as ledger
from voice_studio.graph.trace_batch import read_batch


def _series(run, rounds):
    """First use is reported separately. The OS page cache is not cleared."""
    times, cpu = [], []
    for _ in range(rounds + 1):
        started, active = perf_counter_ns(), process_time_ns()
        result = run()
        times.append((perf_counter_ns()-started)/1e6)
        cpu.append((process_time_ns()-active)/1e6)
    warm = sorted(times[1:])
    return result, dict(first_ms=times[0], p50_ms=statistics.median(warm),
                        p95_ms=warm[math.ceil(rounds*.95)-1], cpu_ms=statistics.median(cpu[1:]))


def profile(size, rounds=25):
    """Compare 16 individual and 16 scoped queries over exactly the same link version."""
    with TemporaryDirectory() as folder:
        store, draft, links = fixture(Path(folder), 16)
        for seq in range(size):
            ledger.append(store, draft, dict(request_id=str(seq), expected_revision=seq, action="set",
                          object_id="film", field="text", value=str(seq)), trusted=True)
        agent_trace.bind(store, draft, links, 0, expected_editor_revision=size)
        report = {"revisions": size, "rounds": rounds}
        for label, count in (("unique", 16), ("repeat", 1)):
            queries = [dict(origin=links[i % count]["source"]) for i in range(16)]

            def separate():
                return [agent_trace.traverse(store, draft, **q) for q in queries]

            baseline, single = _series(separate, rounds)
            batch, combined = _series(lambda: read_batch(store, draft, queries), rounds)
            if batch["results"] != baseline:
                raise AssertionError("Different graph result")
            report[label] = dict(single=single, batch=combined, hits=batch["hits"],
                                 examined=batch["examined"], separate_edges=sum(r["examined"] for r in baseline))
        report["database_bytes"] = sum(p.stat().st_size for p in store.root.glob("*.sqlite*"))
        report["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform != "darwin":
            report["peak_rss_bytes"] *= 1024
        return report


if __name__ == "__main__":
    print(json.dumps(profile(int(sys.argv[1])), indent=2))
