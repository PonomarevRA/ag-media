"""Opt-in Core ML CPU encoder for single-speaker windows in the Studio pilot."""

import json
import os
from pathlib import Path
from collections import OrderedDict
from tempfile import TemporaryDirectory
from time import perf_counter

from voice_studio import inference_pilot as pilot
from voice_studio.core.optional_runtime import runtime_environment
from voice_studio.vision.face_reid import unit_vector

SOURCE = "1a331345f04805badbb495c775a6ddffcdd1a732567d5ec8b3d5749e3c7a5e4b"
MANIFEST = "63cc4f7ba84deb9f118e49ab1177a760965e579d91634a4ea8315d495048fdcb"
PROVIDER = "CoreMLExecutionProvider"


def requested():
    """Leave other Studio builds and the normal Sherpa baseline unchanged."""
    return pilot.enabled() and os.getenv("AG_MEDIA_ERES_COREML") == "1"


def worker_environment(base=None):
    """Expose ORT and NumPy only in the opt-in embedding worker."""
    extra = ("gigaam",) if requested() else ()
    return runtime_environment("sherpa", base, extra_groups=extra)


class Rejected(ValueError):
    """A safe reason code for rejecting an unqualified accelerator."""


def _verified(path, expected):
    """Check local artifacts against pinned hashes before passing them to native code."""
    if pilot.digest(path) != expected:
        raise Rejected("digest_mismatch")
    return path


def _session(path, threads, directory):
    """Collect a trace of the first call and require the CPU-only compute policy."""
    import onnxruntime as ort

    if PROVIDER not in ort.get_available_providers():
        raise Rejected("provider_unavailable")
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.add_free_dimension_override_by_name("N", 1)
    options.enable_profiling = True
    options.profile_file_prefix = str(Path(directory) / "eres")
    policy = {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUOnly"}
    providers = [(PROVIDER, policy), "CPUExecutionProvider"]
    session = ort.InferenceSession(str(path), options, providers=providers)
    session.disable_fallback()
    actual = session.get_provider_options().get(PROVIDER, {})
    if session.get_providers()[0] != PROVIDER or not policy.items() <= actual.items():
        raise Rejected("provider_policy")
    return session


def _observed(session):
    """Count actual Core ML kernels, excluding CPU nodes and session metadata."""
    trace = Path(session.end_profiling())
    rows = json.loads(trace.read_bytes())
    kernels = sum(row.get("cat") == "Node" and row.get("args", {}).get("provider") == PROVIDER
                  for row in rows)
    if kernels < 1:
        raise Rejected("provider_unobserved")
    return kernels


def _check_accuracy(vector, reference):
    """Require component and cosine agreement with Sherpa on the first real window."""
    if len(reference) != 512:
        raise Rejected("reference_shape")
    import numpy as np

    diff = float(np.max(np.abs(np.subtract(vector, reference))))
    cosine = float(np.dot(vector, reference))
    if not (diff <= 1e-5 and abs(1.0 - cosine) <= 1e-6):
        raise Rejected("reference_drift")
    return diff


class GuardedEncoder:
    """Keep one verified session per resident model, retaining the native fallback."""

    def __init__(self, weights, threads, native):
        """Defer all optional imports and I/O until a supported window arrives."""
        self.weights = Path(weights)
        self.native = native
        self.threads = threads
        self.disabled = ""
        self.session = None
        self.frontends = OrderedDict()

    def _features(self, pcm, frames):
        """Read Sherpa's mean-normalized fbank using a weightless Flatten model."""
        import numpy as np
        from voice_studio.speech.speaker_review import native_embedding_extractor

        name = f"features-{frames}.onnx"
        path = _verified(self.root / name, self.hashes[name])
        # Cache only the immutable graph. Each utterance still gets an empty stream.
        frontend = self.frontends.pop(name, None)
        if frontend is None:
            frontend = native_embedding_extractor(path, self.threads)
        self.frontends[name] = frontend
        if len(self.frontends) > 4:
            self.frontends.popitem(last=False)
        stream = frontend.create_stream()
        stream.accept_waveform(16000, np.asarray(pcm, dtype=np.float32) / 32768)
        stream.input_finished()
        if not frontend.is_ready(stream):
            raise Rejected("frontend_not_ready")
        return np.asarray(frontend.compute(stream), dtype=np.float32).reshape(1, frames, 80)

    def _predict(self, session, pcm, frames):
        """Supply the exact time dimension after three stride-two convolutions.

        Core ML dynamic Shape/Gather returned NaNs in the variance correction.
        The pilot graph replaces only that length computation with a scalar input.
        """
        import numpy as np

        inputs = {"x": self._features(pcm, frames),
                  "/pool/Cast_output_0": np.array([(frames + 7) // 8], dtype=np.float32)}
        output = session.run(["embedding"], inputs)[0]
        if output.shape != (1, 512) or not np.isfinite(output).all():
            raise Rejected("invalid_output")
        vector = unit_vector(output[0].tolist())
        if not vector:
            raise Rejected("zero_output")
        return vector

    def _qualify(self, pcm, frames, reference):
        """Publish the session only after placement and numerical checks pass."""
        _verified(self.weights, SOURCE)
        self.root = Path(os.environ["AG_MEDIA_ERES_MODELS"])
        manifest = _verified(self.root / "manifest.txt", MANIFEST)
        self.hashes = {}
        for line in manifest.read_text(encoding="ascii").splitlines():
            digest, name = line.split()
            self.hashes[name] = digest
        path = _verified(self.root / "eres.onnx", self.hashes["eres.onnx"])
        with TemporaryDirectory(prefix="eres-") as directory:
            session = _session(path, self.threads, directory)
            vector = self._predict(session, pcm, frames)
            kernels = _observed(session)
        error = _check_accuracy(vector, reference)
        self.session = session
        pilot.event("eres_coreml", status="ready", backend="coreml_cpu",
                    frames=frames, observed_kernels=kernels, max_abs_error=error)
        return vector

    def embed(self, pcm, rate, fast, native_predict):
        """On any failed qualification or prediction, reuse the original PCM unchanged."""
        started = perf_counter()
        frames = (len(pcm) + 80) // 160  # Sherpa rounds to the nearest 10 ms at 16 kHz.
        reason = self.disabled
        reference = None
        if rate != 16000 or not 24 <= frames <= 400:
            reason = "unsupported_window"
        if not reason:
            if self.session is None:
                reference = native_predict(self.native, pcm, rate, fast)
            try:
                if self.session is None:
                    vector = self._qualify(pcm, frames, reference)
                else:
                    vector = self._predict(self.session, pcm, frames)
            except Exception as exc:
                # Never log library messages, which can include user paths or data.
                reason = str(exc) if isinstance(exc, Rejected) else type(exc).__name__
                self.disabled = reason
                self.session = None
                self.frontends.clear()
        if reason:
            vector = reference if reference is not None else native_predict(self.native, pcm, rate, fast)
        pilot.event("eres_coreml", status="fallback" if reason else "call",
                    backend="sherpa" if reason else "coreml_cpu", reason=reason,
                    frames=frames, elapsed_ms=round((perf_counter() - started) * 1000, 4))
        return vector
