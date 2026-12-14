"""Conservative ONNX axis-zero analysis and offline batch specialization.

A candidate still needs independent per-sample numerical validation. Only
shape operands are rewritten, never learned parameters or the source file.
"""
from collections import Counter
from pathlib import Path

import onnx
from onnx import helper, numpy_helper

# Operators with one activation input and sample-local semantics in inference.
LOCAL = {
    "Abs", "AveragePool", "Cast", "Clip", "Conv", "ConvTranspose", "Elu",
    "Erf", "Exp", "GlobalAveragePool", "GlobalMaxPool", "Identity", "InstanceNormalization",
    "LeakyRelu", "Log", "Neg", "PRelu", "QLinearConv", "Relu", "Sigmoid", "Sqrt", "Tanh",
}
POINTWISE = {"Add", "Div", "Mul", "Pow", "Sub", "Max", "Min"}
REDUCTIONS = {"ReduceMean", "ReduceSum", "ReduceMax", "ReduceMin", "ReduceProd"}


def _load(path):
    """Do not resolve paths embedded in input graphs during inspection."""
    try:
        return onnx.load(str(path), load_external_data=False)
    except Exception as exc:
        raise ValueError(f"Unable to read ONNX model ({type(exc).__name__})") from exc


def _port(value):
    """Represent symbolic, absent and zero-valued dimensions without conflating them."""
    t = value.type.tensor_type
    shape = None
    if t.HasField("shape"):
        shape = []
        for dim in t.shape.dim:
            kind = dim.WhichOneof("value")
            shape.append(getattr(dim, kind) if kind else None)
    return dict(name=value.name, dtype=onnx.TensorProto.DataType.Name(t.elem_type), shape=shape)


def _constants(graph):
    """Index inline tensors by value name, supporting both forms of ONNX constants."""
    constants = {item.name: item for item in graph.initializer}
    for node in graph.node:
        if node.op_type == "Constant" and not node.domain and len(node.output) == 1:
            for attr in node.attribute:
                if attr.name == "value":
                    constants[node.output[0]] = attr.t
    return constants


def _vector(tensor):
    """Read only small static shape vectors, never arbitrary weight arrays."""
    if tensor is None or len(tensor.dims) != 1 or tensor.dims[0] > 64:
        raise ValueError("expected a short constant vector")
    return numpy_helper.to_array(tensor).tolist()


def _axes(node, rank, constants, attrs):
    """Normalize explicit axes and reject operations that touch the batch axis."""
    if "axes" in attrs:
        axes = attrs["axes"]
    elif len(node.input) > 1:
        axes = _vector(constants.get(node.input[1]))
    else:
        raise ValueError(f"{node.op_type} without explicit axes")
    if node.op_type == "Unsqueeze":
        rank += len(axes)
    if not axes or any(axis % rank == 0 for axis in axes):
        raise ValueError(f"{node.op_type} on batch axis")
    return len(axes)


def _shape_op(node, rank, constants, edits, attrs):
    """Only specialize literal leading extents in Reshape and full-rank Resize."""
    if node.op_type == "Reshape":
        index = 1
    elif len(node.input) > 3 and node.input[3]:
        index = 3
    else:
        index = 2 if len(node.input) > 2 else 1
    if node.op_type == "Resize":
        if "axes" in attrs or attrs.get("coordinate_transformation_mode") in (
                b"tf_crop_and_resize", b"tf_half_pixel_for_nn"):
            raise ValueError("unsupported Resize axes or coordinate transform")
        if attrs.get("keep_aspect_ratio_policy", b"stretch") != b"stretch":
            raise ValueError("Resize can rescale the batch axis")
    name = node.input[index]
    vector = _vector(constants.get(name))
    if not vector:
        raise ValueError("empty shape")
    if node.op_type == "Reshape":
        if vector[0] == 0 and not attrs.get("allowzero"):
            return len(vector)
    elif len(vector) != rank:
        raise ValueError("partial Resize")
    if vector[0] != 1:
        raise ValueError(f"{node.op_type} changes batch dimension")
    if node.op_type == "Reshape" or index == 3:
        edits.add(name)
    return len(vector)


def _node_rank(node, ranks, constants, edits, opset):
    """Propagate the independent sample axis or stop at the first unproven operation."""
    kind = node.op_type
    attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
    active = [ranks[x] for x in node.input if x in ranks]
    if not active:
        return None
    rank = active[0]
    if kind in POINTWISE or kind == "Concat":
        if any(r != rank for r in active):
            raise ValueError(f"{kind} would misalign batch axes")
        for key in node.input:
            weight = constants.get(key)
            if weight is not None and (len(weight.dims) > rank or
                    (len(weight.dims) == rank and weight.dims[0] != 1)):
                raise ValueError("constant broadcast may change batch axis")
        if kind in POINTWISE:
            return rank
        if len(active) != len(node.input):
            raise ValueError("Concat includes unbatched values")
    elif node.input[0] not in ranks or len(active) != 1:
        raise ValueError(f"{kind} requires a single batched activation")

    if kind in LOCAL or (kind == "MaxPool" and not any(node.output[1:])):
        return rank
    if kind in {"QuantizeLinear", "DequantizeLinear"} and attrs.get("axis", 1) % rank != 0:
        return rank
    if kind == "BatchNormalization" and not attrs.get("training_mode") and len(node.output) == 1:
        return rank
    if kind in {"Concat", "Split", "Softmax", "LogSoftmax"}:
        default = -1 if opset >= 13 else 1
        if kind == "Split":
            default = 0
        if attrs.get("axis", default) % rank == 0:
            raise ValueError(f"{kind} on batch axis")
        return rank
    if kind == "Transpose" and attrs.get("perm", [None])[0] == 0:
        return rank
    if kind == "Flatten" and attrs.get("axis", 1) == 1:
        return 2
    if kind == "Gemm" and rank == 2 and not attrs.get("transA"):
        return 2
    if kind in {"MatMul", "QLinearMatMul"} and rank >= 2:
        right = constants.get(node.input[3 if kind == "QLinearMatMul" else 1])
        if right is not None and len(right.dims) == 2:
            return rank
    if kind in {"QLinearAdd", "QLinearMul"} and node.domain == "com.microsoft":
        right = constants.get(node.input[3])
        if right is not None and len(right.dims) < rank:
            return rank
    if kind in {"Reshape", "Resize"}:
        return _shape_op(node, rank, constants, edits, attrs)
    if kind in REDUCTIONS or kind in {"Squeeze", "Unsqueeze"}:
        count = _axes(node, rank, constants, attrs)
        if kind == "Unsqueeze":
            return rank + count
        return rank - count if kind == "Squeeze" or not attrs.get("keepdims", 1) else rank
    raise ValueError(f"cannot establish sample independence through {kind}")


def _track_extent(node, ranks, constants, shapes, extents, scalars):
    """Recognize pooling statistics derived only from non-batch dimensions.

    Speaker embedding models use the time extent to correct sample variance.
    A shape vector may only flow into a fixed Gather that excludes axis zero.
    """
    op = node.op_type
    args = node.input
    if op == "Shape" and not node.attribute and args[0] in ranks:
        shapes[node.output[0]] = ranks[args[0]]
        return True
    if op == "Gather" and args[0] in shapes:
        rank = shapes[args[0]]
        indices = _vector(constants.get(args[1]))
        if len(indices) != 1 or not 0 < abs(indices[0]) < rank:
            raise ValueError("shape lookup could depend on batch size")
        extents.add(node.output[0])
        return True
    if op == "ReduceProd" and len(args) == 1 and args[0] in extents:
        if not any(a.name == "keepdims" and a.i == 0 for a in node.attribute):
            raise ValueError("expected scalar extent")
    elif op in POINTWISE and any(key in scalars for key in args):
        for key in args:
            if key not in scalars and (key not in constants or constants[key].dims):
                return False
    elif op != "Cast" or args[0] not in scalars:
        return False
    scalars.add(node.output[0])
    return True


def _plan(model, constants, inputs, outputs):
    """Collect sample-local ranks and editable constants without modifying the model."""
    graph = model.graph
    if len(inputs) != 1 or not outputs or not inputs[0]["shape"]:
        raise ValueError("requires one input with known rank and at least one output")
    batch = inputs[0]["shape"][0]
    if isinstance(batch, int) and batch != 1:
        raise ValueError("fixed input batch is not one")
    if graph.sparse_initializer or model.functions or model.training_info:
        raise ValueError("sparse, function or training graph")
    if any(t.data_location == onnx.TensorProto.EXTERNAL for t in constants.values()):
        raise ValueError("external data requires separate handling")
    opset = next((v.version for v in model.opset_import if not v.domain), 0)
    if opset < 9:
        raise ValueError("requires opset >= 9")
    ranks = {inputs[0]["name"]: len(inputs[0]["shape"])}
    edits = set()
    shapes, extents, scalars = {}, set(), set()
    for node in graph.node:
        if node.domain and (node.domain != "com.microsoft" or node.op_type not in {"QLinearAdd", "QLinearMul"}):
            raise ValueError(f"unverified domain {node.domain}")
        if node.op_type == "Constant" and node.output[0] in constants:
            continue
        if _track_extent(node, ranks, constants, shapes, extents, scalars):
            continue
        if any(key and key not in ranks and key not in constants and key not in scalars for key in node.input):
            raise ValueError(f"{node.op_type} uses unresolved values")
        rank = _node_rank(node, ranks, constants, edits, opset)
        if rank is None:
            raise ValueError(f"unsupported constant computation {node.op_type}")
        for key in node.output:
            if key:
                ranks[key] = rank
    for port in outputs:
        shape = port["shape"]
        if not shape or ranks.get(port["name"]) != len(shape) or (isinstance(shape[0], int) and shape[0] != 1):
            raise ValueError("output batch dimension is not preserved")
    for node in graph.node:
        for index, key in enumerate(node.input):
            if key in edits and (node.op_type, index) not in {("Reshape", 1), ("Resize", 3)}:
                raise ValueError("shape constant also used as data")
    return edits


def _analysis(model):
    """Report a hypothesis only. Unsupported graphs remain inspectable."""
    graph = model.graph
    constants = _constants(graph)
    inputs = [_port(x) for x in graph.input if x.name not in constants]
    outputs = [_port(x) for x in graph.output]
    operators = Counter(n.op_type for n in graph.node)
    edits = set()
    try:
        edits = _plan(model, constants, inputs, outputs)
        mode = "static" if inputs[0]["shape"][0] == 1 else "dynamic"
        reasons = []
    except (ValueError, KeyError, IndexError, TypeError, ArithmeticError) as error:
        mode = "unsupported"
        reasons = [str(error)]
    batch = dict(candidate=not reasons, mode=mode, reasons=reasons, shape_constants=len(edits))
    report = dict(inputs=inputs, outputs=outputs, operators=dict(operators), nodes=len(graph.node),
                  opsets={v.domain or "ai.onnx": v.version for v in model.opset_import}, batch=batch)
    return report, constants, edits


def describe(path: Path) -> dict:
    """Summarize top-level ONNX operations, tensor types and axis-zero batching potential."""
    return _analysis(_load(path))[0]


def specialize(path: Path, size: int, target: Path) -> None:
    """Write an independent checked ONNX candidate to a new path or raise ValueError."""
    if type(size) is not int or not 1 <= size < 2**31:
        raise ValueError("invalid batch size")
    model = _load(path)
    report, constants, edits = _analysis(model)
    if not report["batch"]["candidate"]:
        raise ValueError(report["batch"]["reasons"][0])
    try:
        onnx.checker.check_model(model)
        for key in edits:
            tensor = constants[key]
            vector = numpy_helper.to_array(tensor).copy()
            vector[0] = size
            tensor.CopyFrom(numpy_helper.from_array(vector, name=tensor.name))
        for value in [*model.graph.input, *model.graph.output]:
            if value.name not in constants:
                value.type.tensor_type.shape.dim[0].dim_value = size
        # Exporters often annotate every intermediate with N=1. Infer anew.
        del model.graph.value_info[:]
        onnx.checker.check_model(model, full_check=True)
        payload = model.SerializeToString()
    except Exception as error:
        raise ValueError(f"invalid specialized graph ({type(error).__name__})") from error
    try:
        with Path(target).open("xb") as stream:
            stream.write(payload)
    except OSError as error:
        raise ValueError(f"cannot create batch candidate ({type(error).__name__})") from error
