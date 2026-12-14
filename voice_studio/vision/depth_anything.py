"""Optional local relative-depth inference with pinned Depth Anything V2 Small weights."""

from hashlib import file_digest
import os
from time import perf_counter

from voice_paths import model_path
from voice_studio.core.optional_runtime import runtime_ready


MODEL_PARTS = ("vision", "depth-anything-v2-small-q4f16.onnx")
MODEL_SHA256 = "eca72971aea64216d767c70c534160de53b5435b588d362bac6dbd5a73f9bf1e"
MODEL_BYTES = 19_126_267
# The existing GigaAM environment supplies ONNX Runtime and NumPy independently of its speech weights.
RUNTIME = "gigaam"


class DepthUnavailable(Exception):
    """Report a missing or unusable optional model without interrupting other analysis."""


def depth_resource():
    """Keep bundled weights pinned and resolve opt-in compatible ONNX providers in this run."""
    from voice_studio.mod_runtime import execution_scope, model_resource
    from voice_studio.mods import ModError

    default = "builtin.depth-anything"
    try:
        with execution_scope() as snapshot:
            provider = snapshot.selected("vision.depth", default=default)
            path = model_path(*MODEL_PARTS)
            if provider == default:
                return path, None
            target = model_resource("vision.depth", default, path)
            return target, provider
    except ModError as exc:
        raise DepthUnavailable("provider-unavailable") from exc


def model_stamp():
    """Return the optional model identity for the scene cache without starting inference."""
    if os.environ.get("VOICE_DEPTH_ASSIST") == "0" or not runtime_ready(RUNTIME):
        return None
    try:
        path, provider = depth_resource()
        stat = path.stat()
    except (DepthUnavailable, OSError):
        return None
    if provider:
        return [provider, stat.st_size, stat.st_mtime_ns]
    if stat.st_size != MODEL_BYTES:
        return None
    return [MODEL_SHA256, stat.st_size, stat.st_mtime_ns]


def model_dimensions(image_shape, input_shape):
    """Resize near 518 while preserving aspect ratio and the model's 14-pixel patch grid."""
    height, width = image_shape[:2]
    fixed_height, fixed_width = input_shape[-2:]
    # Cap the long edge on dynamic exports to bound CPU work.
    scale = 518 / max(width, height)
    model_height = fixed_height if isinstance(fixed_height, int) and fixed_height > 0 else max(14, round(scale * height / 14) * 14)
    model_width = fixed_width if isinstance(fixed_width, int) and fixed_width > 0 else max(14, round(scale * width / 14) * 14)
    # Extremely wide or tall inputs can otherwise exhaust the worker.
    return min(model_width, 1036), min(model_height, 1036)


class DepthEstimator:
    """Reuse one CPU session across a small number of independently sampled frames."""

    def __init__(self, path=None):
        import onnxruntime as ort

        self.provider = None
        if path is None:
            path, self.provider = depth_resource()
        if self.provider is None:
            with path.open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != MODEL_SHA256:
                    raise DepthUnavailable("weights-integrity")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        if self.provider is None:
            from voice_studio.flow_ort import attach
            self.session = attach(path, self.session)
        self.input = self.session.get_inputs()[0]

    def estimate(self, image):
        """Return same-size relative proximity in [0, 1] with high values in the foreground."""
        import cv2
        import numpy as np

        width, height = model_dimensions(image.shape, self.input.shape)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pixels = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        pixels = (pixels / 255 - np.array([.485, .456, .406], np.float32)) / np.array([.229, .224, .225], np.float32)
        dtype = np.float16 if self.input.type == "tensor(float16)" else np.float32
        tensor = np.ascontiguousarray(pixels.transpose(2, 0, 1)[None], dtype=dtype)
        output = np.squeeze(self.session.run(None, {self.input.name: tensor})[0]).astype(np.float32)
        if output.ndim != 2 or not np.isfinite(output).all():
            raise DepthUnavailable("invalid-output")
        near = cv2.resize(output, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
        # Outliers on the clip border should not set the scale for every region.
        low, high = np.percentile(near, [3, 97])
        if high - low <= 1e-5:
            raise DepthUnavailable("flat-output")
        return np.clip((near - low) / (high - low), 0, 1)


class DepthPass:
    """Keep optional inference failures and elapsed time visible to calling stages."""

    def __init__(self, *, enabled=True, estimator=None):
        enabled = enabled and os.environ.get("VOICE_DEPTH_ASSIST") != "0"
        self.enabled = enabled and (estimator is not None or model_stamp() is not None)
        self.available = self.enabled
        self.status = "not-needed" if self.enabled else "unavailable" if enabled else "disabled"
        self.estimator = estimator
        self.elapsed_ms = 0
        self.frames = 0
        self.reason = None
        self.failures = 0

    def estimate(self, image):
        """Skip an invalid frame and stop the pass after a runtime or integrity failure."""
        if not self.available:
            return None
        started = perf_counter()
        try:
            if self.estimator is None:
                self.estimator = DepthEstimator()
            depth = self.estimator.estimate(image)
            self.frames += 1
            self.status = "partial" if self.failures else "ok"
            return depth
        except DepthUnavailable as error:
            self.reason = str(error)
            self.available = self.reason != "weights-integrity"
        except Exception:
            # ONNX Runtime raises several different exception classes across versions.
            self.reason = "inference-failed"
            self.available = False
        finally:
            self.elapsed_ms += round(1000 * (perf_counter() - started))
        self.failures += 1
        self.status = "partial" if self.frames else "failed"
        return None

    def report(self):
        """Describe the sampled result independently of the detector's status."""
        model = getattr(self.estimator, "provider", None) or "Depth Anything V2 Small · Q4F16"
        report = {"status": self.status, "model": model,
                  "enabled": self.enabled, "frames": self.frames, "elapsedMs": self.elapsed_ms}
        if self.reason:
            report["reason"] = self.reason
        return report
