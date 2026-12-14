"""Light-ASD inference with shared visual features and bounded device buffers."""
from contextlib import ExitStack
from copy import deepcopy
from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from voice_studio import accelerator_pool, inference_pilot as policy
from voice_studio.model_manager import MANAGER
from voice_studio.core import accelerators
from voice_studio.workers import asd_edges
from voice_studio.workers.asd_edges import MAX_FRAMES, STEP, visual_blocks


class SpatialPool(torch.nn.Module):
    """Express a 1x3x3 video max pool as independent spatial planes on MPS."""

    def forward(self, x):
        """Preserve both channel and time axes without changing temporal support."""
        batch, channels, time, _, _ = x.shape
        y = torch.nn.functional.max_pool2d(x.flatten(1, 2), 3, 2, padding=1)
        return y.reshape(batch, channels, time, *y.shape[-2:])


class SpatialMax(torch.nn.Module):
    """Reduce only the spatial dimensions of the final visual activations."""

    def forward(self, x):
        """Match AdaptiveMaxPool2d((1,1)) on finite activations."""
        return x.amax((-1, -2), keepdim=True)


def windows(count):
    """Return all six ordered voting schedules, including clipped suffixes."""
    return [[(start, min(count, start + size)) for start in range(0, count, size)]
            for size in range(STEP, MAX_FRAMES + 1, STEP)]


VISUAL = (1, MAX_FRAMES, 112, 112)
ACOUSTIC = (1, 4 * MAX_FRAMES, 13)


def vote_groups(features, *, batch):
    """Keep scalar CPU reduction order and pack equal-length accelerator windows up to 150 frames."""
    if not batch:
        for pair in features:
            yield [pair]
        return
    groups = {}
    for start, end in features:
        groups.setdefault(end - start, []).append((start, end))
    for duration, pairs in groups.items():
        width = MAX_FRAMES // duration
        for offset in range(0, len(pairs), width):
            yield pairs[offset:offset + width]


class DeviceScorer:
    """One synchronous worker owns the network and all reusable input allocations."""

    def __init__(self, network, classifier, device, precision, hybrid=False):
        """Keep the original CPU modules intact for a retry on any device failure."""
        device = accelerator_pool.resolve_device(device, fallback=False)
        self.device = device
        self.dtype = torch.float16 if precision == "fp16" else torch.float32
        self.hybrid = hybrid
        self.failed = False
        self.model = deepcopy(network)
        if device.type == "mps":
            self.model.visualEncoder.pool1 = SpatialPool()
            self.model.visualEncoder.pool2 = SpatialPool()
            self.model.visualEncoder.maxpool = SpatialMax()
            if not hybrid:
                # The audio tensor has four dimensions. Only its last axis is pooled.
                self.model.audioEncoder.pool1 = torch.nn.MaxPool2d((1, 3), (1, 2), (0, 1))
                self.model.audioEncoder.pool2 = torch.nn.MaxPool2d((1, 3), (1, 2), (0, 1))
        if hybrid:
            self.model.visualEncoder.to(device=device, dtype=self.dtype)
            self.fc = classifier.FC
        else:
            self.model.to(device=device, dtype=self.dtype)
            self.fc = deepcopy(classifier.FC).to(device=device, dtype=self.dtype)
        self.head_device = torch.device("cpu") if hybrid else device
        self.head_dtype = torch.float32 if hybrid else self.dtype
        self.visual = torch.empty(VISUAL) if device.type == "cpu" else None
        self.acoustic = torch.empty(ACOUSTIC) if self.head_device.type == "cpu" else None

    def _head(self, features, audio, buffer):
        """Keep GRU states independent and collect scores in the original vote order."""
        scores = {}
        for group in vote_groups(features, batch=self.device.type != "cpu"):
            start, end = group[0]
            duration = end - start
            acoustic = buffer[:, :duration * 4 * len(group)].view(len(group), duration * 4, 13)
            if len(group) == 1:
                clips = audio[start * 4:end * 4]
                visual = features[start, end]
            else:
                clips = np.stack([audio[a * 4:b * 4] for a, b in group])
                visual = torch.cat([features[bounds] for bounds in group], dim=0)
            acoustic.copy_(torch.from_numpy(clips.astype(np.float32, copy=False)))
            embedded = self.model.forward_audio_frontend(acoustic)
            visual = visual.to(device=self.head_device, dtype=self.head_dtype)
            hidden = self.model.forward_audio_visual_backend(embedded, visual)
            values = self.fc(hidden)[:, 1].reshape(len(group), duration)
            for index, bounds in enumerate(group):
                scores[bounds] = values[index]
        return scores

    @torch.inference_mode()
    def score(self, video, audio):
        """Lease GPU inputs through the blocking host transfer, then average the six votes."""
        schedule = windows(len(video))
        with ExitStack() as stack:
            visual, acoustic = self.visual, self.acoustic
            if visual is None:
                visual = stack.enter_context(accelerator_pool.POOL.lease(
                    VISUAL, self.dtype, self.device, synchronized=True))
            if acoustic is None:
                acoustic = stack.enter_context(accelerator_pool.POOL.lease(
                    ACOUSTIC, self.head_dtype, self.head_device, synchronized=True))
            features = asd_edges.embeddings(self.model, video, schedule, visual)
            scores = self._head(features, audio, acoustic)
            votes = [torch.cat([scores[bounds] for bounds in vote]) for vote in schedule]
            result = torch.stack(votes).float().cpu().numpy()
        if not np.isfinite(result).all():
            raise ValueError("Invalid Light-ASD device result")
        return np.mean(result, axis=0, dtype=np.float64)


def devices(*, verify=False):
    """Add DirectML adapters only when installed on Windows and usable from this process."""
    candidates = accelerators.torch_devices(torch, verify=verify)
    if sys.platform != "win32" or os.getenv("AG_MEDIA_PILOT_DEVICE", "auto") != "auto":
        return candidates
    try:
        import torch_directml
        count = torch_directml.device_count()
    except FAILURES:
        return candidates
    for index in range(count):
        try:
            address = f"directml:{index}"
            if verify:
                accelerator_pool.resolve_device(address, fallback=False)
            candidates[address] = {"name": torch_directml.device_name(index), "backend": "directml"}
        except FAILURES:
            continue
    return candidates


def adapter(choice):
    """Resolve the requested route against visible hardware, including explicit device indices."""
    base = choice.removesuffix("-hybrid")
    if base in {"directml", "dml"}:
        base = "directml:0"
    elif base.startswith("dml:"):
        base = "directml:" + base[4:]
    elif base in {"metal", "metal:0", "mps:0"}:
        base = "mps"
    return accelerators.resolve(base, devices())


def signature(weights):
    """Match the calibration to this runtime, model architecture, device and weights."""
    vendor = Path(__file__).resolve().parents[1] / "vendor" / "light_asd"
    paths = [Path(__file__), Path(asd_edges.__file__), Path(accelerator_pool.__file__), *sorted(vendor.glob("*.py"))]
    return {
        "host": policy.host(),
        "weights": policy.digest(Path(weights)),
        "torch": str(torch.__version__),
        "devices": devices(),
        "cuda": getattr(torch.version, "cuda", None),
        "hip": getattr(torch.version, "hip", None),
        "policy": policy.digest(Path(accelerators.__file__)),
        "modules": [policy.digest(path) for path in paths],
    }


def calibrated(weights):
    """A missing or stale calibration always routes to the original CPU implementation."""
    try:
        data = json.loads((policy.home() / "asd-profile.json").read_text())
        if (isinstance(data, dict) and data.get("approved") is True
                and data.get("signature") == signature(weights)):
            return data.get("device")
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
        pass
    return "cpu"


@lru_cache(maxsize=1)
def resident(network, classifier, device, precision, hybrid):
    """Keep at most one acceleration backend per serial worker process."""
    return DeviceScorer(network, classifier, device, precision, hybrid)


FAILURES = accelerators.ERRORS + (MemoryError, ImportError,)


def select(network, classifier, weights):
    """Use a locally qualified backend or an explicit pilot experiment."""
    if not policy.enabled():
        return None
    choice = os.getenv("AG_MEDIA_ASD_DEVICE", "auto")
    precision = os.getenv("AG_MEDIA_ASD_PRECISION", "fp32")
    if choice == "auto":
        choice = calibrated(weights)
        precision = "fp32"
    if choice == "cpu" or not isinstance(choice, str):
        return None
    if choice == "cpu-shared":
        device = "cpu"
    else:
        if not MANAGER.plan().gpu:
            policy.event("asd_fallback", reason="budget")
            return None
        device = adapter(choice)
        if device is None:
            policy.event("asd_fallback", reason="unavailable")
            return None
    if precision not in ("fp32", "fp16") or (device == "cpu" and precision != "fp32"):
        return None
    try:
        scorer = resident(network, classifier, device, precision, choice.endswith("-hybrid"))
    except FAILURES as exc:
        policy.event("asd_fallback", reason=type(exc).__name__)
        return None
    if scorer.failed:
        return None
    policy.event("asd_selected", device=choice, precision=precision)
    return scorer


def attempt(scorer, video, audio):
    """Disable a failed backend until worker retirement and request a full CPU retry."""
    if scorer is None or scorer.failed:
        return None
    try:
        result = scorer.score(video, audio)
        if getattr(scorer, "visual", None) is None:
            policy.event("asd_pool", **accelerator_pool.POOL.stats())
        return result
    except FAILURES as exc:
        scorer.failed = True
        policy.event("asd_fallback", reason=type(exc).__name__)
        return None
