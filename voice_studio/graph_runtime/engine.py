"""Run one ONNX graph with explicit provider priority and reusable host I/O."""
from contextlib import contextmanager, ExitStack
from collections import Counter
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .buffers import SHARED

CPU = "CPUExecutionProvider"
ACCELERATORS = ("CUDAExecutionProvider", "ROCMExecutionProvider", "DmlExecutionProvider",
                "CoreMLExecutionProvider", "OpenVINOExecutionProvider", "MIGraphXExecutionProvider")
TYPES = {"tensor(float)": np.float32, "tensor(float16)": np.float16, "tensor(double)": np.float64,
         "tensor(int64)": np.int64, "tensor(int32)": np.int32, "tensor(uint8)": np.uint8,
         "tensor(int8)": np.int8, "tensor(bool)": np.bool_}


def providers(allow_accelerators):
    """Offer installed compute providers only. Execution is verified in a separate trace."""
    available = ort.get_available_providers()
    yield CPU
    if allow_accelerators:
        for provider in ACCELERATORS:
            if provider in available:
                yield provider


def session(model, provider=CPU, *, optimized=True, trace=None, export=None):
    """Let ORT partition supported nodes and hand the remainder to CPU kernels."""
    if provider not in providers(True):
        raise ValueError("Unknown or unavailable provider")
    opt = ort.SessionOptions()
    opt.log_severity_level = 3
    opt.intra_op_num_threads = opt.inter_op_num_threads = 1
    opt.graph_optimization_level = (ort.GraphOptimizationLevel.ORT_ENABLE_ALL if optimized
                                    else ort.GraphOptimizationLevel.ORT_DISABLE_ALL)
    opt.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    if provider == "DmlExecutionProvider":
        opt.enable_mem_pattern = False
    if trace is not None:
        opt.enable_profiling = True
        opt.profile_file_prefix = str(trace)
    if export:
        opt.optimized_model_filepath = str(export)
    requested = [provider, CPU] if provider != CPU else [CPU]
    runtime = ort.InferenceSession(str(model), sess_options=opt, providers=requested)
    if runtime.get_providers()[0] != provider:
        raise RuntimeError("Accelerator initialization fell back to CPU")
    runtime.disable_fallback()
    return runtime


def placement(runtime):
    """Count kernel executions by provider rather than inferring them from driver presence."""
    trace = Path(runtime.end_profiling())
    counts = Counter()
    for entry in json.loads(trace.read_bytes()):
        provider = entry.get("args", {}).get("provider")
        if entry.get("cat") == "Node" and provider:
            counts[provider] += 1
    return dict(counts)


class Runner:
    """Pack input rows on axis zero. Let ORT allocate unknown output shapes safely."""

    def __init__(self, runtime, pool=SHARED):
        """Use a fresh binding per call so concurrent runs never alias live buffers."""
        self.runtime, self.pool = runtime, pool
        self.inputs = {item.name for item in runtime.get_inputs()}
        self.outputs = runtime.get_outputs()

    @contextmanager
    def run(self, rows):
        """Yield borrowed outputs in declared order until the consumer has finished."""
        if not rows or any(set(row) != self.inputs for row in rows):
            raise ValueError("Input names differ from the model contract")
        with ExitStack() as stack:
            feeds = {}
            for name in self.inputs:
                first = rows[0][name]
                if len(rows) == 1:
                    feeds[name] = np.ascontiguousarray(first) if first.ndim else first
                    continue
                if not first.ndim or first.shape[0] != 1:
                    raise ValueError("Batch inputs need a singleton leading dimension")
                buf = stack.enter_context(self.pool.lease((len(rows), *first.shape[1:]), first.dtype))
                for i, row in enumerate(rows):
                    item = row[name]
                    if item.shape != first.shape or item.dtype != first.dtype:
                        raise ValueError("Incompatible input rows")
                    buf[i] = item[0]
                feeds[name] = buf
            if not all(item.type in TYPES and item.shape and
                       all(type(d) is int and d > 0 for d in item.shape) for item in self.outputs):
                yield self.runtime.run(None, feeds)
                return
            binding = self.runtime.io_binding()
            for name, array in feeds.items():
                binding.bind_cpu_input(name, array)
            results = []
            for item in self.outputs:
                buf = stack.enter_context(self.pool.lease(item.shape, TYPES[item.type]))
                results.append(buf)
                binding.bind_output(item.name, "cpu", 0, buf.dtype.type, buf.shape, buf.ctypes.data)
            self.runtime.run_with_iobinding(binding)
            binding.synchronize_outputs()
            yield results

    def predict(self, rows):
        """Return owned arrays for callers that retain results past a single inference."""
        with self.run(rows) as outputs:
            return [value.copy() for value in outputs]
