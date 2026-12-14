"""Adapt built-in ONNX workers to local, source-bound optimization profiles."""
from pathlib import Path
from time import perf_counter

from voice_paths import model_path
from voice_studio import flow_native, inference_pilot as policy

DIRECT = {"v4_rnnt_encoder.int8.onnx": "gigaam-v4", "v4_rnnt_advance.onnx": "gigaam-v4",
          "depth-anything-v2-small-q4f16.onnx": "vision"}


def attach(source, runtime):
    """Preserve native worker budgets and override paths unless a built-in model matches."""
    if not flow_native.enabled():
        return runtime
    path = Path(source)
    try:
        if path.name in DIRECT and path.samefile(model_path(DIRECT[path.name], path.name)):
            return DirectSession(path, runtime)
    except OSError:
        pass
    return runtime


def local_runner(source):
    """Limit deployment to the original graph and exact CPU parity on the first input."""
    folder = policy.home() / "flow-profiles" / source.name
    if not (folder / "profile.json").is_file():
        return None
    from voice_studio.graph_runtime import engine, profile
    qualified = profile.resolve(source, folder)
    if qualified is None:
        return None
    path, settings = qualified
    if settings["width"] != 1 or settings["provider"] != engine.CPU:
        return None
    if settings["kind"] not in ("source", "fp32") or settings["sha256"] != policy.digest(source):
        return None
    return engine.Runner(engine.session(path))


class DirectSession:
    """Observe private worker calls. Reject a slower candidate against the actual worker."""

    def __init__(self, path, original):
        """One session per model with no persistent record of the input tensors."""
        self.name = path.name
        self.original = original
        self.checked = False
        self.runner = None
        try:
            self.runner = local_runner(path)
        except Exception as error:
            policy.event("flow_unavailable", model=self.name, reason=type(error).__name__)

    def get_inputs(self):
        """Ask the original session for input shape and precision."""
        return self.original.get_inputs()

    def run(self, names, data):
        """Benchmark the same request once, retaining the worker's own output on this call."""
        start = perf_counter()
        if self.runner:
            try:
                result = self._trial(names, data)
            except Exception as error:
                self.runner = None
                policy.event("flow_retry", model=self.name, reason=type(error).__name__)
                result = self.original.run(names, data)
        else:
            result = self.original.run(names, data)
        policy.event("flow_model", model=self.name, backend="ort", scope="direct",
                     calls=1, elapsed_ms=round((perf_counter()-start)*1000, 4), hits=0)
        return result

    def _trial(self, names, data):
        """Retry unavailable kernels, invalid tensors or a public output contract change."""
        import numpy as np
        ready = perf_counter()
        outputs = self.runner.predict([data])
        elapsed = perf_counter() - ready
        if names:
            keys = [port.name for port in self.runner.outputs]
            outputs = [outputs[keys.index(name)] for name in names]
        if not all(np.isfinite(value).all() for value in outputs):
            raise ValueError("Invalid candidate output")
        if self.checked:
            return outputs
        start = perf_counter()
        reference = self.original.run(names, data)
        cost = perf_counter() - start
        matching = len(outputs) == len(reference) and all(
            a.dtype == b.dtype and np.array_equal(a,b) for a,b in zip(outputs, reference))
        if not matching or elapsed >= .95 * cost:
            self.runner = None
        self.checked = True
        policy.event("flow_probe", model=self.name, identical=matching, selected=self.runner is not None)
        return reference
