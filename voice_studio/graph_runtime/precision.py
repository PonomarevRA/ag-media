"""Build separate low-precision ONNX candidates for later numerical and timing checks."""
from graphlib import TopologicalSorter
from pathlib import Path
from tempfile import TemporaryDirectory


def _prepare(path, onnx):
    """Treat embedded initializers as fixed model parameters, never as calibration inputs."""
    model = onnx.load(path, load_external_data=False)
    graph = model.graph
    if any(w.data_location == onnx.TensorProto.EXTERNAL for w in graph.initializer):
        raise ValueError("Precision conversion requires an embedded ONNX model")
    if any(n.op_type in {"QuantizeLinear", "DequantizeLinear", "DynamicQuantizeLinear"} for n in graph.node):
        raise ValueError("Model already contains quantization boundaries")
    if any(w.data_type == onnx.TensorProto.FLOAT16 for w in graph.initializer):
        raise ValueError("Model already contains FP16 weights")
    if model.ir_version < 4:
        raise ValueError("Fixed initializers require ONNX IR version 4 or newer")
    # Older exporters also list weight tensors as optional graph inputs.
    weights = {w.name for w in graph.initializer}
    inputs = [x for x in graph.input if x.name not in weights]
    del graph.input[:]
    graph.input.extend(inputs)
    onnx.checker.check_model(model)
    return model


def _interface(graph):
    """Capture public feed and fetch names, order and dtypes before in-place conversion."""
    inputs = [(x.name, x.type.tensor_type.elem_type) for x in graph.input]
    outputs = [(x.name, x.type.tensor_type.elem_type) for x in graph.output]
    return inputs, outputs


def _order_casts(graph):
    """Sort inserted boundary casts and merge identical casts of shared Resize scales."""
    nodes, seen = [], set()
    for node in graph.node:
        if node.op_type == "Cast":
            key = node.SerializeToString()
            if key in seen:
                continue
            seen.add(key)
        nodes.append(node)
    owner = {}
    for i, node in enumerate(nodes):
        for name in node.output:
            if name:
                owner[name] = i
    order = TopologicalSorter()
    for i, node in enumerate(nodes):
        order.add(i, *(owner[name] for name in node.input if name in owner))
    del graph.node[:]
    graph.node.extend(nodes[i] for i in order.static_order())


def _half(model, onnx):
    """Preserve FP32 I/O while converting eligible operators and stored parameters."""
    from onnxruntime.transformers.float16 import convert_float_to_float16

    model = convert_float_to_float16(model, keep_io_types=True)
    _order_casts(model.graph)
    if not any(w.data_type == onnx.TensorProto.FLOAT16 and w.dims for w in model.graph.initializer):
        raise ValueError("No FP16 weights were produced")
    return model


def _int8(model, calibration, out, onnx):
    """Use CPU MinMax calibration for signed activation and weight QDQ boundaries."""
    import numpy as np
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

    names = {x.name for x in model.graph.input}
    if not calibration:
        raise ValueError("INT8 requires representative calibration data")
    for row in calibration:
        if set(row) != names:
            raise ValueError("Calibration input names differ from the model inputs")
        if not all(np.isfinite(value).all() for value in row.values()):
            raise ValueError("Non-finite calibration data")

    class Reader(CalibrationDataReader):
        """Pass original feed dictionaries to ORT without copying model inputs."""

        def __init__(self):
            """Start a fresh ordered calibration pass."""
            self.rows = iter(calibration)

        def get_next(self):
            """Return None only after consuming the complete calibration set."""
            return next(self.rows, None)

    opset = next(v.version for v in model.opset_import if v.domain in ("", "ai.onnx"))
    quantize_static(model, out, Reader(), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                    op_types_to_quantize=["Conv", "Gemm", "MatMul"],
                    per_channel=opset >= 13, calibration_providers=["CPUExecutionProvider"])
    result = onnx.load(out)
    weights = {w.name for w in result.graph.initializer if w.data_type == onnx.TensorProto.INT8 and w.dims}
    nodes = result.graph.node
    # Zero points alone would give a misleading indication of compressed weights.
    if not any(n.op_type == "QuantizeLinear" for n in nodes) or not any(
            n.op_type == "DequantizeLinear" and n.input[0] in weights for n in nodes):
        raise ValueError("No calibrated INT8 weights were produced")
    return result


def convert(path: Path, kind: str, calibration: list[dict], target: Path) -> None:
    """Atomically publish a checked candidate. Callers must still validate task quality."""
    if kind not in ("fp16", "int8"):
        raise ValueError("Expected fp16 or int8")
    try:
        import onnx

        path, target = Path(path), Path(target)
        if path.resolve() == target.resolve() or (target.exists() and path.samefile(target)):
            raise ValueError("Conversion must not replace the source model")
        model = _prepare(path, onnx)
        interface = _interface(model.graph)
        with TemporaryDirectory(dir=target.parent) as folder:
            staging = Path(folder) / "candidate.onnx"
            if kind == "fp16":
                result = _half(model, onnx)
            else:
                result = _int8(model, calibration, staging, onnx)
            if _interface(result.graph) != interface:
                raise ValueError("Conversion changed the external tensor contract")
            onnx.checker.check_model(result)
            onnx.save(result, staging)
            staging.replace(target)
    except (ValueError, RuntimeError):
        raise
    except Exception as exc:
        # ORT and protobuf use separate native exception hierarchies.
        raise RuntimeError(f"{kind} conversion failed ({type(exc).__name__})") from exc
