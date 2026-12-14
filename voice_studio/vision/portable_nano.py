"""Optional single-image NanoDet provider, preserving OpenCV decoding and recovery."""
import os
from pathlib import Path

from voice_studio import inference_pilot as policy

MODEL_SHA = "4b82da9944b88577175ee23a459dce2e26e6e4be573def65b1055dc2d9720186"
HEADS = ("792", "795", "814", "817", "836", "839")
PROVIDERS = {"cpu": "CPUExecutionProvider", "cuda": "CUDAExecutionProvider",
             "rocm": "ROCMExecutionProvider", "directml": "DmlExecutionProvider",
             "coreml": "CoreMLExecutionProvider", "openvino": "OpenVINOExecutionProvider"}


def selected():
    """Never select a provider silently or override a CPU-only launch."""
    name = os.getenv("AG_MEDIA_NANODET_PROVIDER", "opencv").lower()
    if not policy.enabled() or os.getenv("AG_MEDIA_NANODET_BATCH", "1") in ("2", "4"):
        return None
    if name not in PROVIDERS:
        return None
    if name != "cpu":
        from voice_studio.model_manager import MANAGER
        if os.getenv("AG_MEDIA_PILOT_DEVICE", "auto") != "auto" or not MANAGER.plan().gpu:
            return None
    return PROVIDERS[name]


def create_session(weights, provider):
    """Check that the requested provider actually opened the pinned model."""
    import onnxruntime as ort

    if provider not in PROVIDERS.values() or provider not in ort.get_available_providers():
        raise ValueError("unavailable provider")
    if policy.digest(Path(weights)) != MODEL_SHA:
        raise ValueError("unknown NanoDet export")
    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    if provider == PROVIDERS["directml"]:
        options.enable_mem_pattern = False
    session = ort.InferenceSession(str(weights), sess_options=options, providers=[provider])
    if not session.get_providers() or session.get_providers()[0] != provider:
        raise ValueError("provider initialization failed")
    if hasattr(session, "disable_fallback"):
        session.disable_fallback()
    return session


def run(session, data):
    """Restore OpenCV head order explicitly, then validate each tensor."""
    import numpy as np
    outputs = session.run(list(HEADS), {"input.1": data})
    if len(outputs) != 6:
        raise ValueError("incomplete NanoDet output")
    for i, head in enumerate(outputs):
        shape = (1, (52 >> (i // 2)) ** 2, 32 if i % 2 else 80)
        if head.shape != shape or head.dtype != np.float32 or not np.isfinite(head).all():
            raise ValueError("invalid NanoDet head")
    return outputs


class QualifiedSession:
    """One lazy session per detector. Revert permanently on the first failure."""

    def __init__(self, weights):
        """Leave the existing CPU path untouched unless the operator opts in."""
        self.provider = selected()
        self.weights = weights
        self.session = None

    def infer(self, data, reference):
        """Check the first real frame against OpenCV before trusting the native session."""
        if not self.provider:
            return reference()
        baseline = None
        try:
            if self.session is None:
                self.session = create_session(self.weights, self.provider)
                baseline = reference()
            outputs = run(self.session, data)
            if baseline is not None:
                import numpy as np
                for expected, result in zip(baseline, outputs, strict=True):
                    if expected.shape != result.shape or not np.allclose(expected, result, atol=1e-4, rtol=1e-4):
                        raise ValueError("provider parity")
                policy.event("nano_session", provider=self.provider)
            return outputs
        except Exception as exc:
            # ONNX Runtime uses provider-specific native exceptions outside RuntimeError.
            policy.event("nano_fallback", provider=self.provider, reason=type(exc).__name__)
            self.session = self.provider = None
            return baseline if baseline is not None else reference()
