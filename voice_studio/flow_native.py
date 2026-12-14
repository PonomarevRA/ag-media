"""Measure native model calls and reuse exact inputs within one worker job only."""
from array import array
from copy import deepcopy
import os
from pathlib import Path
from time import perf_counter
from weakref import finalize

from voice_paths import model_path
from voice_studio import inference_pilot as policy

MODELS = {
    "yunet.onnx": ("vision",),
    "sface-int8.onnx": ("vision",),
    "facial_expression_recognition_mobilefacenet_2022july.onnx": ("vision",),
    "model.int8.onnx": ("audio-tagging", "zipformer-small-int8"),
    "embedding.onnx": ("diarization",),
    "segmentation.onnx": ("diarization",),
}


def enabled():
    """Only opt in for a pilot worker with native optimizations permitted."""
    return policy.enabled() and os.getenv("AG_MEDIA_FLOW_ONNX", "auto") != "off"


def builtin(path, name):
    """Keep foreign model paths out of builtin-specific optimizations and telemetry."""
    if not enabled() or not path:
        return False
    try:
        return Path(path).samefile(model_path(*MODELS[name], name))
    except (OSError, ValueError):
        return False


class Counters:
    """Emit only aggregate counts and wall time, with no features, frames or paths."""

    def __init__(self, name, backend, scope):
        """Start a counter for one model in the current job."""
        self.name, self.backend, self.scope = name, backend, scope
        self.calls = self.hits = 0
        self.elapsed = 0.

    def add(self, start, hit):
        """Include cache lookup and result copying in observed cost."""
        self.calls += 1
        self.hits += int(hit)
        self.elapsed += perf_counter() - start
        if self.calls == 64:
            self.flush()

    def flush(self):
        """Flush the final partial group when the worker or detector is released."""
        if self.calls:
            policy.event("flow_model", model=self.name, backend=self.backend, scope=self.scope,
                         calls=self.calls, elapsed_ms=round(self.elapsed * 1000, 4), hits=self.hits)
            self.calls = self.hits = 0
            self.elapsed = 0.


class NativeCalls:
    """Bind bounded exact reuse to one loaded model instance, never to a process-global path."""

    def __init__(self, model, name, backend, *, budget=512*1024, scope="native"):
        """A new detector, network or audio job gets a new identity and empty entries."""
        self.model = model
        self.budget = budget
        self.entries = []
        self.bytes = 0
        self.misses = 0
        self.skip = 0
        self.stats = Counters(name, backend, scope)
        self.finish = finalize(self, self.stats.flush)

    def call(self, data, operation):
        """Snapshot typed pixels or PCM and return independent copies of small native results."""
        start = perf_counter()
        view = memoryview(data)
        key = None
        if self.skip:
            self.skip -= 1
        elif view.nbytes <= self.budget:
            key = (view.format, view.shape, view.tobytes())
            for cached, result in self.entries:
                if cached == key:
                    self.misses = 0
                    copy = deepcopy(result)
                    self.stats.add(start, True)
                    return copy
        result = operation(self.model, data)
        if key is not None:
            # Model-specific outputs are bounded by 500 boxes, 527 labels or one vector.
            while self.bytes + view.nbytes > self.budget or len(self.entries) >= 4:
                old_key, _ = self.entries.pop(0)
                self.bytes -= len(old_key[-1])
            self.entries.append((key, deepcopy(result)))
            self.bytes += view.nbytes
            self.misses += 1
            if self.misses >= 12:
                # A continuous camera often never repeats pixels. Sample again after 48 calls.
                self.entries.clear()
                self.bytes = self.misses = 0
                self.skip = 48
        self.stats.add(start, False)
        return result


class FaceDetector:
    """One fixed-size, fixed-threshold YuNet worker for the current video."""

    def __init__(self, detector):
        """Retain at most 2 MiB of recent BGR frames for this inference lane."""
        self.calls = NativeCalls(detector, "yunet.onnx", "opencv", budget=2*1024**2)

    def detect(self, image):
        """Keep the original OpenCV return shape, including missing face detections."""
        return self.calls.call(image, lambda model, data: model.detect(data))


def wrap_yunet(detector, path):
    """Wrap the pilot's private fixed-size detector only for the installed YuNet."""
    if builtin(path, "yunet.onnx"):
        from voice_studio.mod_runtime import is_replacement
        if not is_replacement("vision.faces", "builtin.yunet"):
            return FaceDetector(detector)
    return detector


def pcm_floats(pcm):
    """Convert signed PCM16 exactly, limiting temporary Python floats to a short block."""
    output = array("f")
    for start in range(0, len(pcm), 16384):
        output.extend(array("f", [x / 32768 for x in pcm[start:start+16384]]))
    return output
