"""Bridge an approved local NanoDet graph into Studio without importing ONNX at boot."""
import os
from voice_studio import inference_pilot as policy
from .profile import directory


def requested():
    """Explicit legacy switches take precedence over a local graph profile."""
    return (policy.enabled() and os.getenv("AG_MEDIA_GRAPH", "auto") == "auto"
            and not os.getenv("AG_MEDIA_NANODET_PROVIDER")
            and not os.getenv("AG_MEDIA_NANODET_BATCH")
            and (directory()/"profile.json").is_file())


class NanoPlan:
    """One accelerated session per detector. Validate against that detector on first use."""

    def __init__(self, path, data):
        """Keep lazy initialization cheap for detectors only used for postprocessing."""
        self.path = path
        self.width = data["width"]
        self.provider = data["provider"]
        self.kind = data["kind"]
        self.runner = None
        self.failed = False

    def infer(self, data, reference):
        """Validate one complete group before allowing any frame to leave this lane."""
        from . import engine
        from .quality import compare
        from voice_studio.vision.portable_nano import HEADS
        import numpy as np
        if self.failed:
            return None
        try:
            first = self.runner is None
            if first:
                runtime = engine.session(self.path, self.provider)
                names = [entry.name for entry in runtime.get_outputs()]
                if len(names) != len(HEADS):
                    raise ValueError("Unexpected output contract")
                self.order = [names.index(name) for name in HEADS]
                self.runner = engine.Runner(runtime)
            raw = self.runner.predict([{"input.1": data}])
            heads = [raw[i] for i in self.order]
            for i, head in enumerate(heads):
                expected = (self.width, (52 >> (i//2))**2, 32 if i%2 else 80)
                if head.shape != expected or head.dtype != np.float32 or not np.isfinite(head).all():
                    raise ValueError("Invalid graph output")
            if first:
                for i in range(self.width):
                    baseline = reference(data[i:i+1])
                    if not compare(baseline, [head[i:i+1] for head in heads])[0]:
                        raise ValueError("First input parity failed")
                policy.event("graph_selected", width=self.width, provider=self.provider, kind=self.kind)
            return heads
        except Exception as exc:
            self.runner = None
            self.failed = True
            policy.event("graph_fallback", reason=type(exc).__name__)
            return None


def load(weights):
    """Return no plan when the model, host, user ceilings or local graph changed."""
    if not requested():
        return None
    try:
        from .profile import resolve
        from .engine import CPU
        from voice_studio.model_manager import MANAGER
        from voice_studio.vision.portable_nano import MODEL_SHA
        from pathlib import Path
        if policy.digest(Path(weights)) != MODEL_SHA:
            return None
        chosen = resolve(weights, directory(), nano=True)
        if chosen:
            path, data = chosen
            limits = MANAGER.plan()
            if data["width"] <= limits.vision_batch and (data["provider"] == CPU or limits.gpu):
                return NanoPlan(path, data)
    except Exception as exc:
        policy.event("graph_unavailable", reason=type(exc).__name__)
    return None
