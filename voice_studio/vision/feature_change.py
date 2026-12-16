"""Local-change veto on the shared NanoDet frontier, never a standalone skip rule."""
import json
from pathlib import Path

import numpy as np

from voice_studio.vision.nano_features import FEATURES, FRONTIER
from voice_studio.vision.portable_nano import MODEL_SHA

PARAMETERS = Path(__file__).with_suffix(".json")
POOLING = "abs-channel-mean-top1-4-16-global-mean-std-v1"


def pooled_difference(previous, current):
    """Return five symmetric spatial summaries for two unmodified FP32 feature maps."""
    for data in (previous, current):
        if not isinstance(data, np.ndarray) or data.shape != FEATURES or data.dtype != np.float32:
            raise ValueError(f"Expected shared float32 features with shape {FEATURES}")
    # Keep peak evidence for tiny controls. A large global response can instead
    # indicate lighting or compression differences distributed across the frame.
    try:
        with np.errstate(over="raise", invalid="raise"):
            delta = np.subtract(current, previous)
            np.abs(delta, out=delta)
            cells = delta.mean(axis=1).ravel()
            if not np.isfinite(cells).all():
                raise ValueError("Nonfinite change map")
            cells.partition(-16)
            strongest = np.sort(cells[-16:])
            return np.array([strongest[-1], strongest[-4:].mean(), strongest.mean(),
                             cells.mean(), cells.std()], dtype=np.float64)
    except FloatingPointError as exc:
        raise ValueError("Invalid change map") from exc


class ChangeHead:
    """Load a single linear logit with fixed training normalization folded into its weights."""

    def __init__(self):
        """Reject coefficients trained on a different graph frontier or pooling recipe."""
        try:
            cfg = json.loads(PARAMETERS.read_text(encoding="utf-8"))
            if (cfg["model_sha256"] != MODEL_SHA or cfg["frontier"] != FRONTIER
                    or cfg["pooling"] != POOLING):
                raise ValueError("Incompatible change classifier")
            self.weights = np.asarray(cfg["weights"], dtype=np.float64)
            self.bias = float(cfg["bias"])
        except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
            raise ValueError("Could not load change classifier") from exc
        if self.weights.shape != (5,) or not np.isfinite(self.weights).all() or not np.isfinite(self.bias):
            raise ValueError("Invalid change classifier coefficients")

    def changed(self, previous_features, current_features):
        """True requests full inference. False leaves all other vetoes in effect."""
        features = pooled_difference(previous_features, current_features)
        score = self.bias + float(self.weights @ features)
        if not np.isfinite(score):
            raise ValueError("Nonfinite change score")
        return score >= 0
