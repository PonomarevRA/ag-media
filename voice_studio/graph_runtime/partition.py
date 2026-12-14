"""Split a flat deterministic ONNX graph at a bounded activation frontier."""

from math import prod

import numpy as np
import onnx


def tensor_spec(value):
    """Require a known non-empty numeric tensor for the transport protocol."""
    tensor = value.type.tensor_type
    if not tensor.HasField("shape"):
        raise ValueError("Missing frontier shape")
    shape = tuple(dim.dim_value for dim in tensor.shape.dim)
    if any(size < 1 for size in shape):
        raise ValueError("Dynamic or empty frontier dimension")
    dtype = np.dtype(onnx.helper.tensor_dtype_to_np_dtype(tensor.elem_type))
    if dtype.kind not in "biuf":
        raise ValueError("Unsupported tensor dtype")
    return shape, dtype


def validate(model):
    """Reject graphs with hidden dependencies, mutable state or external weights."""
    graph = model.graph
    if model.training_info or model.functions or graph.sparse_initializer or model.ir_version < 4:
        raise ValueError("Only flat inference graphs with dense initializers are supported")
    for tensor in graph.initializer:
        if tensor.external_data or tensor.data_location == onnx.TensorProto.EXTERNAL:
            raise ValueError("External data is not transported")
    for node in graph.node:
        if node.domain not in ("", "ai.onnx") or node.op_type.startswith("Random") or node.op_type in (
                "Bernoulli", "Multinomial", "Dropout"):
            raise ValueError("Unsupported domain or non-deterministic node")
        for attr in node.attribute:
            if attr.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS):
                raise ValueError("Nested graph dependencies are not supported")
            for tensor in (attr.t, *attr.tensors):
                if tensor.external_data or tensor.data_location == onnx.TensorProto.EXTERNAL:
                    raise ValueError("External tensor attribute")
    onnx.checker.check_model(model)


def choose_cut(graph, values, inputs, budget):
    """Minimize transfer within the middle half, breaking ties by node balance."""
    last = {}
    for index, node in enumerate(graph.node):
        for name in node.input:
            last[name] = index

    outputs = {v.name for v in graph.output}
    active = {v.name for v in inputs if v.name in last}
    n = len(graph.node)
    best = None
    for cut, node in enumerate(graph.node, start=1):
        # A completed model output must not disappear during a later split.
        if outputs.intersection(node.output):
            break
        for name in node.input:
            if last[name] == cut - 1:
                active.discard(name)
        for name in node.output:
            if name and last.get(name, -1) >= cut:
                active.add(name)
        if not active or not n <= 4 * cut <= 3 * n:
            continue
        size = 0
        try:
            for name in active:
                shape, dtype = tensor_spec(values[name])
                size += prod(shape) * dtype.itemsize
        except (ValueError, KeyError, TypeError):
            continue
        if size > budget:
            continue
        rank = (size, abs(n - 2 * cut), cut)
        if best is None or rank < best[0]:
            best = rank, sorted(active)
    if best is None:
        raise ValueError("No static balanced frontier within the transfer budget")
    rank, names = best
    return rank[2], [values[name] for name in names], rank[0]


def fragment(model, nodes, inputs, outputs, label):
    """Preserve ONNX IR and operator versions, copying only directly used constants."""
    needed = {name for node in nodes for name in node.input}
    constants = [v for v in model.graph.initializer if v.name in needed]
    graph = onnx.helper.make_graph(nodes, label, inputs, outputs, initializer=constants)
    part = onnx.helper.make_model(graph, opset_imports=model.opset_import, ir_version=model.ir_version)
    onnx.checker.check_model(part)
    return part


def split_model(model, max_bytes=32 * 1024 ** 2):
    """Return two ordered stages and transfer metadata, without touching the caller's model."""
    validate(model)
    inferred = onnx.shape_inference.infer_shapes(model)
    graph = inferred.graph
    weights = {v.name for v in graph.initializer}
    inputs = [v for v in graph.input if v.name not in weights]
    values = {v.name: v for v in [*inputs, *graph.value_info]}
    cut, frontier, size = choose_cut(graph, values, inputs, max_bytes)
    left = fragment(inferred, graph.node[:cut], inputs, frontier, "upstream")
    right = fragment(inferred, graph.node[cut:], frontier, graph.output, "downstream")
    report = dict(nodes=[cut, len(graph.node) - cut], tensor_bytes_per_sample=size,
                  tensors=[dict(shape=tensor_spec(v)[0], dtype=str(tensor_spec(v)[1])) for v in frontier])
    return left, right, report
