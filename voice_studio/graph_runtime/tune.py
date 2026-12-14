"""Evaluate per-model backend, graph, batch and precision choices offline."""
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter, process_time

import numpy as np
import onnx
from . import engine, inspect_graph, precision, quality
from .buffers import TensorPool


def describe_optimization(path, dest):
    """Inspect an ORT CPU export for actual fusions. Never ship this host-specific graph."""
    engine.session(path, export=dest)
    model = onnx.load(dest, load_external_data=False)
    ops = Counter(n.op_type for n in model.graph.node)
    fused = Counter(n.op_type for n in model.graph.node if "Fused" in n.op_type or
                    any(attr.name == "activation" for attr in n.attribute))
    return dict(nodes=len(model.graph.node), operators=dict(ops), fused_or_activation=dict(fused))


def timing(fn, count, repeats):
    """Include input packing and synchronization, reporting per-item warm latency."""
    wall, cpu = [], []
    for _ in range(repeats):
        start, ticks = perf_counter(), process_time()
        fn()
        wall.append((perf_counter()-start)*1000/count)
        cpu.append((process_time()-ticks)*1000/count)
    return dict(ms=median(wall), cpu_ms=median(cpu), wall_samples_ms=wall)


def measure(path, provider, width, held, reference, semantic, folder, repeats, budget, optimize=True):
    """Keep tracing out of measured runs. Reject silent CPU fallback and numerical changes."""
    pool = TensorPool(budget)
    groups = [held[i:i+width] for i in range(0, len(held), width)]
    probe = engine.session(path, provider, optimized=optimize, trace=folder/"trace")
    with engine.Runner(probe, pool).run(groups[0]):
        pass
    placement = engine.placement(probe)
    del probe
    if not placement.get(provider):
        return dict(ok=False, reason="no_kernel_on_requested_provider", placement=placement)
    started = perf_counter()
    candidate = engine.Runner(engine.session(path, provider, optimized=optimize), pool)
    with candidate.run(groups[0]):
        pass
    setup_ms = (perf_counter()-started)*1000
    result = quality.evaluate(candidate, held, reference, width, semantic)
    result.update(placement=placement, setup_ms=setup_ms)

    def forward():
        """Measure the same prepared tensors for every candidate, including the batch pack."""
        for group in groups:
            with candidate.run(group):
                pass

    result.update(timing(forward, len(held), repeats))
    result["pool"] = pool.usage()
    result["cost_ms"] = result["ms"] + setup_ms / 128
    return result


def pack_calibration(rows, size):
    """Never use validation examples to fill the final calibration group."""
    if size == 1:
        return rows
    return [{key: np.concatenate([r[key] for r in rows[i:i+size]]) for key in rows[0]}
            for i in range(0, len(rows)-size+1, size)]


def variants(source, folder, width, calibration, records, base_kind):
    """Start from the pristine source at each width, changing one precision at a time."""
    raw = source
    if width > 1:
        raw = folder / f"n{width}.onnx"
        try:
            inspect_graph.specialize(source, width, raw)
        except ValueError as exc:
            records.append(dict(width=width, ok=False, reason="specialize", error=type(exc).__name__))
            return
    yield base_kind, raw
    for kind in ("fp16", "int8"):
        path = folder / f"n{width}-{kind}.onnx"
        try:
            precision.convert(raw, kind, pack_calibration(calibration, width), path)
        except (ValueError, RuntimeError, OSError, MemoryError) as exc:
            records.append(dict(width=width, kind=kind, ok=False, reason="conversion", error=type(exc).__name__))
            continue
        yield kind, path


def winner(records, ceiling):
    """Require five percent headroom after setup amortized over 128 items."""
    valid = [r for r in records if r.get("ok") and r["cost_ms"] <= 0.95 * ceiling]
    return min(valid, key=lambda r: r["cost_ms"], default=None)


def optimize(source, folder, calibration, held, *, widths=(1,2,4), repeats=3,
             task=None, allow_gpu=True, budget=64*1024**2):
    """Compare converted graphs with untouched CPU output before permitting publication."""
    quality.validate_inputs(calibration, held)
    info = inspect_graph.describe(source)
    raw = onnx.load(source, load_external_data=False)
    if any(w.data_location == onnx.TensorProto.EXTERNAL for w in raw.graph.initializer):
        raise ValueError("Use a self-contained ONNX model")
    mixed = any(value.data_type in (onnx.TensorProto.FLOAT16, onnx.TensorProto.INT8, onnx.TensorProto.BFLOAT16)
                for value in raw.graph.initializer)
    base_kind = "source" if mixed else "fp32"
    del raw
    reference = engine.session(source, optimized=False)
    expected = [reference.run(None, row) for row in held]
    names = [v.name for v in reference.get_outputs()]
    semantic = task.checker(names, held) if task else None
    records, paths = [], {}
    report = dict(graph=info, calibration_rows=len(calibration), validation_rows=len(held),
                  precision_contract="source precision is unchanged for the fp32 control",
                  task_check=task.name if task else None, candidates=records)
    del reference
    report["optimized_cpu"] = describe_optimization(source, folder/"optimized.onnx")
    baseline = measure(source, engine.CPU, 1, held, expected, None, folder, repeats, budget, False)
    if not baseline["ok"]:
        raise ValueError("Invalid CPU reference")
    report["baseline"] = baseline
    ceiling = baseline["cost_ms"]
    if task:
        report["application_baseline"] = task.measure(held, repeats)
        ceiling = min(ceiling, report["application_baseline"]["ms"])
    for width in widths:
        if width > 1 and (not info["batch"]["candidate"] or len(held) % width):
            records.append(dict(width=width, ok=False, reason="unsupported_batch_or_tail"))
            continue
        for kind, path in variants(source, folder, width, calibration, records, base_kind):
            paths[width, kind] = path
            for provider in engine.providers(allow_gpu):
                row = dict(kind=kind, width=width, provider=provider, bytes=path.stat().st_size)
                records.append(row)
                try:
                    row.update(measure(path, provider, width, held, expected, semantic, folder, repeats, budget))
                except Exception as exc:
                    # Each native provider has its own exception types. Keep other trials independent.
                    row.update(ok=False, reason="runtime", error=type(exc).__name__)
                print(provider, kind, width, row["ok"], row.get("ms", row.get("reason")), flush=True)
    choice = winner(records, ceiling)
    report.update(selected=choice, ceiling_ms=ceiling, amortization_items=128)
    return report, paths[choice["width"], choice["kind"]] if choice else None


def arrays(folder):
    """Accept named numeric NPZ feeds with no object loading or pickle support."""
    rows = []
    for path in sorted(Path(folder).glob("*.npz")):
        with np.load(path, allow_pickle=False) as inputs:
            rows.append(dict(inputs))
    return rows
