"""Pilot the pinned 25-frame Light-ASD visual encoder on Core ML CPU only."""

from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from voice_studio import inference_pilot
from voice_studio.workers.asd_edges import RADIUS, STEP

WEIGHTS = "d44bc3ea7baa8e0946fa3921311714a630ed8b90a1928fab0dbe30d918909317"
GRAPH = "f25327a3eaa5048cf0a19f16fa26c620cf85199da25761b72a21c5c97355f2c9"
PROVIDER = "CoreMLExecutionProvider"
LIMIT = 1e-4


@lru_cache(maxsize=1)
def _resident(path, digest):
    """Compile only the qualified FP32 graph and disallow placement on the ORT CPU provider."""
    import onnxruntime as ort

    if digest != GRAPH:
        raise ValueError("graph")
    model = path.read_bytes()
    if sha256(model).hexdigest() != GRAPH:
        raise ValueError("graph")
    if PROVIDER not in ort.get_available_providers():
        raise RuntimeError("provider")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    config = {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUOnly"}
    session = ort.InferenceSession(model, options, providers=[(PROVIDER, config)])
    session.disable_fallback()
    if session.get_providers()[0] != PROVIDER:
        raise RuntimeError("provider")
    actual = session.get_provider_options()[PROVIDER]
    if any(actual.get(key) != value for key, value in config.items()):
        raise RuntimeError("placement")
    return Encoder(session)


class Encoder:
    """One serial Studio worker reuses its session but never any track activations."""

    def __init__(self, session):
        """Keep only counters and calibration evidence for this graph instance."""
        self.session = session
        self.calls = 0
        self.checked = False
        self.failed = None
        self.timings = {}

    def slower(self, group):
        """Require three paired quality checks before bypassing a slower track shape."""
        ratios = self.timings.get(group, ())
        return len(ratios) == 3 and min(ratios) > 1.05

    def compare(self, group, core_ns, stock_ns):
        """Use checks already required by the quality guard instead of timing extra calls."""
        if stock_ns > 0 and core_ns > 0:
            ratios = self.timings.setdefault(group, [])
            ratios.append(core_ns / stock_ns)
            del ratios[:-3]

    def predict(self, crops):
        """Synchronously copy one complete 25-frame crop window into the graph."""
        values = np.ascontiguousarray(crops[None], dtype=np.float32)
        self.calls += 1
        result = self.session.run(["embedding"], {"crops": values})[0]
        if result.shape != (1, STEP, 128) or result.dtype != np.float32 or not np.isfinite(result).all():
            raise ValueError("embedding")
        return torch.from_numpy(result)


class Track:
    """Restore the six independent voting schedules from overlapping fixed-width calls."""

    def __init__(self, encoder, video, network):
        """Retain true track endpoints and use only context-complete interior predictions."""
        self.network = network
        self.tiles = {}
        self.base = torch.empty((1, len(video), 128), dtype=torch.float32)
        # Every 25-frame cut needs the exact zero-padded left and right endpoints.
        # Each block sees two neighbouring frames per side, six across three blocks.
        # Insert a bridge at +13 so that the valid interiors touch at every seam.
        last = len(video) - STEP
        stride = STEP - 2 * RADIUS
        for start in range(0, last + 1, STEP):
            self._add(encoder, video, start, last)
            if start < last:
                self._add(encoder, video, min(start + stride, last), last)
        if last not in self.tiles:
            self._add(encoder, video, last, last)

    def _add(self, encoder, video, start, last):
        """Copy valid interior frames, retaining untrimmed endpoints for shorter votes."""
        tile = encoder.predict(video[start:start + STEP])
        self.tiles[start] = tile
        left = RADIUS if start else 0
        right = STEP - RADIUS if start != last else STEP
        self.base[:, start + left:start + right] = tile[:, left:right]

    def window(self, start, end, visual):
        """Never simulate padding by adding black frames to a short final vote."""
        if end - start < STEP:
            return self.network.forward_visual_frontend(visual)
        if end - start == STEP:
            return self.tiles[start]
        result = self.base[:, start:end].clone()
        result[:, :RADIUS] = self.tiles[start][:, :RADIUS]
        result[:, -RADIUS:] = self.tiles[end - STEP][:, -RADIUS:]
        return result


def _segments(scores, ranges):
    """Check the whole track as well as every intersecting speech interval."""
    yield scores
    for start, end in ranges:
        left, right = max(0, start), min(len(scores), end)
        if left < right:
            yield scores[left:right]


def _uncertain(scores, ranges):
    """Recheck decisions near zero, competing peaks and rounded phrase means."""
    if np.min(np.abs(scores)) <= LIMIT:
        return True
    for part in _segments(scores, ranges):
        if len(part) > 1:
            second, top = np.partition(part, -2)[-2:]
            if top - second <= 2 * LIMIT:
                return True
        mean = float(part.mean())
        if round(mean - LIMIT, 3) != round(mean + LIMIT, 3):
            return True
    return False


def _matches(expected, actual, ranges):
    """Require the pilot's logit, sign, peak and three-decimal mean gates."""
    delta = float(np.max(np.abs(expected - actual)))
    if not delta <= LIMIT or np.any((expected >= 0) != (actual >= 0)):
        return False, delta
    for before, after in zip(_segments(expected, ranges), _segments(actual, ranges), strict=True):
        if np.argmax(before) != np.argmax(after) or round(float(before.mean()), 3) != round(float(after.mean()), 3):
            return False, delta
    return True, delta


def _report(frames, calls, reason="", *, checked=False, delta=None):
    """Separate executed visual calls from accepted tracks, including failed probes."""
    inference_pilot.event("light_fp32", status="fallback" if reason else "used", reason=reason,
                          frames=frames, calls=calls, checked=checked, max_abs=delta)


class Pilot:
    """Delegate unsupported tracks and failed quality checks to the unmodified route."""

    def __init__(self, network, encoder=None, reason=""):
        self.network = network
        self.encoder = encoder
        self.reason = reason

    def score(self, video, audio, ranges, accelerated, baseline):
        """Run both routes on first use, uncertain decisions and explicit validation."""
        count = len(video)
        encoder = self.encoder
        reason = self.reason or encoder.failed
        verify = os.getenv("AG_MEDIA_LIGHT_FP32_VERIFY") == "1"
        # Exact tiles avoid the endpoint work needed by a partial last tile.
        group = min(4, count // STEP), count % STEP == 0
        if not reason and count < STEP:
            reason = "short"
        if not reason and not verify and encoder.slower(group):
            reason = "measured-cost"
        if not reason and (video.shape != (count, 112, 112) or video.dtype != np.uint8
                           or audio.shape != (count * 4, 13) or not np.isfinite(audio).all()):
            reason = "input"
        if reason:
            _report(count, 0, reason)
            return baseline()
        before = encoder.calls
        start = perf_counter_ns()
        try:
            track = Track(encoder, video, self.network)
            scores = accelerated(track.window)
            if scores.shape != (count,) or not np.isfinite(scores).all():
                raise ValueError("scores")
        except Exception as exc:
            # ORT raises provider-specific exceptions outside the builtin hierarchy.
            encoder.failed = type(exc).__name__
            _report(count, encoder.calls - before, encoder.failed)
            return baseline()
        elapsed = perf_counter_ns() - start
        check = not encoder.checked or verify
        delta = None
        if check or _uncertain(scores, ranges):
            baseline_start = perf_counter_ns()
            reference = baseline()
            stock = perf_counter_ns() - baseline_start
            ok, delta = _matches(reference, scores, ranges)
            if not ok:
                encoder.failed = "quality"
                _report(count, encoder.calls - before, encoder.failed, checked=True, delta=delta)
                return reference
            if encoder.checked:
                encoder.compare(group, elapsed, stock)
            encoder.checked = True
            inference_pilot.event("light_pair", frames=count, core_us=elapsed // 1000,
                                  stock_us=stock // 1000, blocked=encoder.slower(group))
        _report(count, encoder.calls - before, checked=delta is not None, delta=delta)
        return scores


def select(network, weights, *, replacement, competing):
    """Qualify weights, placement and precision once per scoring request."""
    if replacement or competing or os.getenv("AG_MEDIA_ASD_PRECISION", "fp32") != "fp32":
        return Pilot(network, reason="route")
    try:
        if inference_pilot.digest(Path(weights)) != WEIGHTS:
            return Pilot(network, reason="weights")
        path = Path(os.environ["AG_MEDIA_LIGHT_FP32_MODEL"])
        digest = inference_pilot.digest(path)
        if digest != GRAPH:
            return Pilot(network, reason="graph")
        return Pilot(network, _resident(path, digest))
    except Exception as exc:
        return Pilot(network, reason=type(exc).__name__)
