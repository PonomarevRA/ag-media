"""Measure CPU ONNX kernels in isolated warm executions on bounded synthetic inputs."""
from collections import Counter, defaultdict
from math import prod
from pathlib import Path
import json
from statistics import median
from time import perf_counter, process_time

import numpy as np
from .graph_runtime import engine

SEED = 26014
SIZES = {"batch": 1, "batch_size": 1, "N": 1, "height": 224, "width": 224,
         "frames": 12, "seq_len": 128}


def feeds(inputs):
    """Match the named ASR, waveform, feature and image contracts in the local catalog."""
    rng = np.random.default_rng(SEED)
    values = {}
    lengths = {}
    budget = 32 * 1024**2
    for item in inputs:
        sizes = dict(SIZES)
        # One waveform second or 128 temporal feature vectors.
        if item.name == "x" and item.shape:
            sizes["T"] = 16000 if item.shape[-1] == "T" else 128
        if not item.shape or item.type not in engine.TYPES:
            raise ValueError("unsupported_input")
        shape = [d if isinstance(d, int) else sizes.get(d, 0) for d in item.shape]
        if min(shape) < 1:
            raise ValueError("unknown_dimension")
        dtype = np.dtype(engine.TYPES[item.type])
        budget -= prod(shape) * dtype.itemsize
        if budget < 0:
            raise ValueError("input_budget")
        if dtype.kind == "f":
            values[item.name] = rng.standard_normal(shape, dtype=np.float32).astype(dtype, copy=False)
        elif item.name in ("length", "lengths", "x_lens") and dtype.kind == "i":
            lengths[item.name] = (shape, dtype)
        else:
            raise ValueError("unknown_control")
    contracts = {"x_lens": ("x", 1), "length": ("audio_signal", 2), "lengths": ("projected", 2)}
    for name, (shape, dtype) in lengths.items():
        name_x, axis = contracts[name]
        if name_x not in values or values[name_x].ndim <= axis:
            raise ValueError("unknown_lengths")
        values[name] = np.full(shape, values[name_x].shape[axis], dtype)
    return values


def _events(trace, repeats):
    """Group kernels by complete model runs, excluding the first cold forward."""
    runs = []
    kernels = []
    for event in trace:
        if event.get("cat") == "Session" and event.get("name") == "model_run":
            runs.append((event["ts"], event["ts"] + event["dur"]))
        if event.get("cat") != "Node" or not event.get("name", "").endswith("_kernel_time"):
            continue
        args = event.get("args", {})
        if not args.get("provider"):
            continue
        key = (str(args["node_index"]), args["op_name"], event["name"][:-12], args["provider"])
        kernels.append((event["ts"], event["dur"], key))
    if len(runs) != repeats + 1 or not kernels:
        raise ValueError("incomplete_trace")
    for start, end in sorted(runs)[1:]:
        group = [(ts, dur, key) for ts, dur, key in kernels if start <= ts and ts+dur <= end]
        if not group:
            raise ValueError("missing_kernels")
        yield exclusive(group)


def exclusive(group):
    """Subtract nested kernels from parent If/Loop times on the single sequential CPU lane."""
    stack = []
    sequence = []
    for ts, duration, key in sorted(group, key=lambda event: (event[0], -event[1])):
        while stack and stack[-1][0] <= ts:
            stack.pop()
        if stack:
            end, index = stack[-1]
            if ts + duration > end:
                raise ValueError("overlapping_kernels")
            sequence[index][1] -= duration
        stack.append((ts + duration, len(sequence)))
        sequence.append([key, duration])
    return sequence


def regions(sequence, radius=5):
    """Find three non-overlapping warm execution windows by exclusive duration."""
    width = min(len(sequence), radius)
    windows = []
    for start in range(len(sequence) - width + 1):
        segment = sequence[start:start+width]
        windows.append((sum(us for _, us in segment), start))
    chosen = []
    for duration, start in sorted(windows, reverse=True):
        if any(abs(start - row["start"]) < width for row in chosen):
            continue
        nodes = [dict(index=key[0], op=key[1], name=key[2]) for key, _ in sequence[start:start+width]]
        chosen.append(dict(start=start, exclusive_us=duration, nodes=nodes))
        if len(chosen) == 3:
            break
    return chosen


def summarize(trace, repeats):
    """Sum repeated invocations per run before ranking median exclusive node costs."""
    sequences = list(_events(trace, repeats))
    totals = defaultdict(lambda: [0]*repeats)
    calls = Counter()
    for i, sequence in enumerate(sequences):
        for key, duration in sequence:
            totals[key][i] += duration
            calls[key] += 1
    nodes = []
    for key, times in totals.items():
        index, op, name, provider = key
        nodes.append(dict(index=index, op=op, name=name, provider=provider, calls=calls[key],
                          median_us=median(times), total_us=sum(times)))
    nodes.sort(key=lambda row: -row["median_us"])
    total = sum(row["total_us"] for row in nodes)
    by_op = Counter()
    for node in nodes:
        by_op[node["op"]] += node["total_us"]
    top = [{"op": name, "share_pct": round(us*100/max(1, total), 2)}
           for name, us in by_op.most_common(5)]
    # Select a real run near the median rather than treating graph IDs as adjacent.
    representative = sorted(sequences, key=lambda run: sum(item[1] for item in run))[repeats//2]
    return dict(nodes=nodes, top=nodes[:5], hot_regions=regions(representative),
                top_operators=top, advice=priority(top), executed=len(nodes),
                explicit_fused=sum("Fused" in n["op"] for n in nodes))


def priority(top):
    """Recommend a targeted experiment based on the largest measured operator group."""
    if not top or not top[0]["share_pct"]:
        return "increase_repeats"
    op = top[0]["op"]
    if any(token in op for token in ("Conv", "MatMul", "Gemm", "Attention")):
        return "compare_backend_and_batch"
    if op in ("Cast", "Transpose", "Reshape", "Concat", "Gather", "ReorderOutput"):
        return "reduce_layout_or_copy_cost"
    if op in ("If", "Loop", "LSTM", "GRU"):
        return "profile_sequence_length_and_recurrence"
    return "inspect_top_window"


def measure(path, optimized, repeats, folder):
    """Measure without tracing first. Check output sanity independently of trace timings."""
    start = perf_counter()
    runtime = engine.session(path, optimized=optimized)
    setup_ms = (perf_counter()-start)*1000
    data = feeds(runtime.get_inputs())
    shapes = {name: list(value.shape) for name, value in data.items()}
    original = runtime.run(None, data)
    if not original or not all(a.size and np.isfinite(a).all() for a in original):
        raise ValueError("invalid_outputs")
    del original
    samples, ticks = [], []
    for _ in range(repeats):
        cpu_start = process_time()
        start = perf_counter()
        runtime.run(None, data)
        samples.append(round((perf_counter()-start)*1000, 4))
        ticks.append(round((process_time()-cpu_start)*1000, 4))
    del runtime
    probe = engine.session(path, optimized=optimized, trace=folder/"trace")
    for _ in range(repeats+1):
        probe.run(None, data)
    trace_path = Path(probe.end_profiling())
    del probe
    if trace_path.stat().st_size > 96 * 1024**2:
        raise ValueError("trace_budget")
    result = summarize(json.loads(trace_path.read_bytes()), repeats)
    result.update(status="ok", shapes=shapes, median_ms=median(samples), setup_ms=round(setup_ms, 4),
                  wall_ms=samples, cpu_ms=median(ticks),
                  coverage="runtime_nodes_after_optimization" if optimized else "runtime_nodes_before_optimization")
    return result
