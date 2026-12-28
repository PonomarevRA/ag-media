"""Compare full and automatic verification offline with python -m tools.trace_rebuild_profile."""

from contextlib import nullcontext
import json
from pathlib import Path
import resource
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

from voice_studio.graph import agent_trace, editor_ledger, trace_rebuild
from voice_studio.graph.agent_occurrence import occurrence_reference
from voice_studio.graph.media_graph_store import MediaGraphStore, identify


def fixture(folder, size):
    """
    Prepare size independent statements about distinct sampled frames in a scratch catalog.
    """
    store = MediaGraphStore(folder / "graphs")
    source = folder / "clip"
    source.write_bytes(b"trace-profile")
    nodes = [dict(id=str(i), kind="text_observation", startMs=i, endMs=i + 1, data={}, label=str(i))
             for i in range(size)]
    graph = dict(nodes=nodes, edges=[], coverage={"scene": [dict(status="ok", startMs=0, endMs=size)]})
    snapshot = store.publish(identify(source), dict(kind="video", durationMs=size), graph, "en", {})
    draft = editor_ledger.resolve(store, snapshot["snapshotId"], "lab", "profile", "draft", size)
    links = []
    for node in nodes:
        reference = occurrence_reference(store, draft.key, draft.snapshot, node["id"])
        links.append(dict(id=node["id"], source=dict(kind="claim", id=node["id"]),
                          relation="supported_by", target=dict(kind="observation", reference=reference)))
    return store, draft, links


def measure(size, fraction, mode, repeats=7):
    """
    Alternate a fixed proportion of links and measure warm publication latency and process CPU.

    The full control skips lookup of the previous proof inventory. Peak RSS is the
    entire worker process, including imports, fixture generation and warm-up.
    """
    if not 1 <= size <= 4096 or not 0 < fraction <= 1 or mode not in ("full", "auto"):
        raise ValueError("Expected 1–4096 rows, fraction (0,1] and full or auto")
    with TemporaryDirectory() as tmp:
        store, draft, links = fixture(Path(tmp), size)
        count = max(1, round(size * fraction))
        changed = [dict(link, relation="contradicted_by") for link in links[:count]] + links[count:]
        agent_trace.bind(store, draft, links, 0)
        control = nullcontext()
        if mode == "full":
            control = patch.object(trace_rebuild, "previous", return_value=([], "control"))
        wall, cpu = [], []
        with control:
            for i in range(repeats):
                start, start_cpu = perf_counter_ns(), process_time_ns()
                receipt = agent_trace.bind(store, draft, changed if i % 2 == 0 else links, i + 1)
                cpu.append(round((process_time_ns() - start_cpu) / 1e6, 3))
                wall.append(round((perf_counter_ns() - start) / 1e6, 3))
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform != "darwin":
            peak *= 1024
        return dict(size=size, changed=count, requested=mode, selected=receipt["mode"],
                    wall_ms=wall, cpu_ms=cpu, p50_ms=median(wall), cpu_p50_ms=median(cpu),
                    peak_rss_bytes=peak)


def main():
    """
    Keep memory peaks independent with one sequential subprocess per measured series.
    """
    if len(sys.argv) == 4:
        print(json.dumps(measure(int(sys.argv[1]), float(sys.argv[2]), sys.argv[3])))
        return
    for size, fraction in [(8, .1), (16, .1), (80, .1), (80, .25), (80, .5), (256, .1)]:
        for mode in ("full", "auto"):
            subprocess.run([sys.executable, "-B", "-m", "tools.trace_rebuild_profile",
                            str(size), str(fraction), mode], check=True)


if __name__ == "__main__":
    main()
