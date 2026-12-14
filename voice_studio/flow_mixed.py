"""Offline bounded mixed-precision search for FP32 ONNX convolutional models."""
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from .graph_runtime import engine, precision, quality, tune


def eligible(model):
    """List standard convolutions whose non-activation parameters are fixed FP32 tensors."""
    graph = model.graph
    overrides = {item.name for item in graph.input}
    constants = {item.name for item in graph.initializer
                 if item.data_type == TensorProto.FLOAT and item.name not in overrides}
    result = set()
    for i, node in enumerate(graph.node):
        if node.domain or node.op_type != "Conv" or len(node.input) < 2:
            continue
        if all(name in constants for name in node.input[1:]):
            result.add(i)
    return result


def half_islands(model, indices):
    """Create isolated FP16 convolutions, preserving public outputs and shared FP32 weights."""
    selected = set(indices)
    if not selected or not selected <= eligible(model):
        raise ValueError("Expected fixed FP32 convolutions")
    if any(attr.type in (attr.GRAPH, attr.GRAPHS)
           for node in model.graph.node for attr in node.attribute):
        raise ValueError("Nested references to shared weights are unsupported")
    clone = deepcopy(model)
    graph = clone.graph
    weights = {item.name: item for item in graph.initializer}
    converted = {}
    nodes = []
    for index, node in enumerate(graph.node):
        if index not in selected:
            nodes.append(node)
            continue
        prefix = f"flow_half_{index}"
        for slot, key in enumerate(node.input[1:], 1):
            if key not in converted:
                data = numpy_helper.to_array(weights[key])
                if not np.isfinite(data).all() or np.max(np.abs(data)) > np.finfo(np.float16).max:
                    raise ValueError("Parameter out of FP16 range")
                converted[key] = numpy_helper.from_array(data.astype(np.float16), f"{prefix}_w{slot}")
            node.input[slot] = converted[key].name
        external = node.output[0]
        nodes.append(helper.make_node("Cast", [node.input[0]], [prefix+"_x"], to=TensorProto.FLOAT16))
        node.input[0] = prefix+"_x"
        node.output[0] = prefix+"_y"
        nodes.append(node)
        nodes.append(helper.make_node("Cast", [prefix+"_y"], [external], to=TensorProto.FLOAT))
    del graph.node[:]
    graph.node.extend(nodes)
    # A parameter can still be fetched by a FP32 consumer or a graph output.
    used = {name for node in nodes for name in node.input}
    used.update(port.name for port in graph.output)
    retained = [w for key, w in weights.items() if key not in converted or key in used]
    del graph.initializer[:]
    graph.initializer.extend(retained)
    graph.initializer.extend(converted.values())
    onnx.checker.check_model(clone, full_check=True)
    return clone


def profile(path, rows, folder, *, optimized):
    """Trace real kernels separately from timing. CPU may widen FP16 graph nodes to float."""
    runtime = engine.session(path, optimized=optimized, trace=folder/"precision")
    for row in rows:
        runtime.run(None, row)
    events = json.loads(Path(runtime.end_profiling()).read_bytes())
    for event in events:
        args = event.get("args", {})
        if (event.get("cat") == "Node" and event.get("name", "").endswith("_kernel_time")
                and args.get("provider") == engine.CPU and "Conv" in args.get("op_name", "")):
            yield args, event["dur"]


def rank_layers(path, rows, folder, model):
    """Use unfused CPU indices for source attribution, omitting the cold first observation."""
    layers = eligible(model)
    elapsed = defaultdict(list)
    for args, duration in profile(path, rows, folder, optimized=False):
        index = int(args["node_index"])
        if index in layers and args["op_name"] == "Conv":
            elapsed[index].append(duration)
    scores = []
    for index, values in elapsed.items():
        if len(values) == len(rows):
            scores.append(dict(index=index, median_us=median(values[1:])))
    return sorted(scores, key=lambda score: (-score["median_us"], score["index"]))


def evaluate(path, dataset, folder, repeats):
    """Check all FP32 outputs, decoded decisions and speed against independent references."""
    rows, reference, checker = dataset
    return tune.measure(path, engine.CPU, 1, rows, reference, checker, folder, repeats, 64*1024**2)


def best(records, baseline):
    """Use only the calibration split to nominate a candidate with five percent headroom."""
    qualified = []
    for record in records:
        score = record["calibration"]
        if score.get("ok") and score["cost_ms"] <= baseline["cost_ms"] * 0.95:
            qualified.append(record)
    return min(qualified, key=lambda row: row["calibration"]["cost_ms"], default=None)


def trial(path, model, indices, training, folder, repeats):
    """Isolate an unsupported operator, failed conversion or runtime from other candidates."""
    record = dict(layers=indices)
    try:
        onnx.save(half_islands(model, indices), path)
        record["bytes"] = path.stat().st_size
        record["calibration"] = evaluate(path, training, folder, repeats)
        kernels = list(profile(path, training[0][:1], folder, optimized=True))
        record["traced_half_conv"] = sum(
            any("float16" in slot for slot in args.get("input_type_shape", []))
            for args, _ in kernels)
    except Exception as error:
        record["calibration"] = dict(ok=False, error=type(error).__name__)
    return record


def search(source, train, held, *, tasks=(None, None), limit=4, repeats=3):
    """Try top-k single layers and one combined plan, returning a report and optional model."""
    quality.validate_inputs(train, held)
    if not 1 <= limit <= 16 or len(train) < 2 or not 3 <= repeats <= 20:
        raise ValueError("Require 2+ calibration inputs, limit 1..16 and repeats 3..20")
    # Match the graph runtime's convention for legacy exports with optional weight inputs.
    model = precision._prepare(source, onnx)
    cpu = engine.session(source, optimized=False)
    names = [v.name for v in cpu.get_outputs()]
    datasets = []
    for rows, task in zip((train, held), tasks, strict=True):
        reference = [cpu.run(None, row) for row in rows]
        checker = task.checker(names, rows) if task else None
        datasets.append((rows, reference, checker))
    del cpu
    with TemporaryDirectory() as work:
        return _explore(source, model, *datasets, Path(work), limit, repeats)


def _explore(source, model, training, validation, folder, limit, repeats):
    """Keep held-out diagnostics out of ranking. Never promote another plan after a failure."""
    controls = [evaluate(source, dataset, folder, repeats) for dataset in (training, validation)]
    if not all(item["ok"] for item in controls):
        raise ValueError("Optimized FP32 baseline failed qualification")
    ranked = rank_layers(source, training[0], folder, model)
    top = [score["index"] for score in ranked[:limit]]
    plans = [[index] for index in top]
    if len(top) > 1:
        plans.append(top)
    paths = [folder / f"mixed-{i}.onnx" for i in range(len(plans))]
    trials = [trial(path, model, plan, training, folder, repeats)
              for path, plan in zip(paths, plans, strict=True)]
    nominee = best(trials, controls[0])
    selected = None
    result = None
    for path, record in zip(paths, trials, strict=True):
        if "error" in record["calibration"]:
            continue
        try:
            measured = evaluate(path, validation, folder, repeats)
        except Exception as error:
            measured = dict(ok=False, error=type(error).__name__)
        record["validation"] = measured
        if record is nominee and measured["ok"] and measured["cost_ms"] <= controls[1]["cost_ms"] * .95:
            selected = record["layers"]
            result = onnx.load(path)
    report = dict(precision="FP32 graph with isolated FP16 Conv and FP32 I/O", provider=engine.CPU,
                  runtime=engine.ort.__version__, repeats=repeats, setup_amortization=128,
                  calibration_rows=len(training[0]), validation_rows=len(validation[0]),
                  baseline=dict(calibration=controls[0], validation=controls[1]),
                  unfused_conv_count=len(ranked), ranked=ranked[:limit], trials=trials,
                  nominated=nominee["layers"] if nominee else None, selected=selected)
    return report, result
