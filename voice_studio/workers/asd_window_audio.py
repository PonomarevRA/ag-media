"""Reuse identical CPU audio embeddings across face tracks in a single scoring window."""

from collections import OrderedDict
from copy import copy


class WindowAudio:
    """Expose the pinned model's frontends and keep at most 16 exact acoustic inputs."""

    def __init__(self, model):
        """Borrow the immutable evaluation model without changing its modules or methods."""
        self.visualEncoder = model.visualEncoder
        self.forward_visual_frontend = model.forward_visual_frontend
        self.forward_audio_visual_backend = model.forward_audio_visual_backend
        self._encode = model.forward_audio_frontend
        self._entries = OrderedDict()
        self.hits = self.misses = 0

    def forward_audio_frontend(self, acoustic):
        """Match the full FP32 input after conversion, before the scorer overwrites its buffer."""
        key = (tuple(acoustic.shape), acoustic.numpy().tobytes())
        if key in self._entries:
            self.hits += 1
            self._entries.move_to_end(key)
            return self._entries[key]
        self.misses += 1
        embedding = self._encode(acoustic)
        # The pinned backend adds the two tensors out of place. Its read-only audio
        # result owns 128 floats per frame. Including keys, 16 x 150 frames fit in 1.65 MiB.
        if len(self._entries) == 16:
            self._entries.popitem(last=False)
        self._entries[key] = embedding
        return embedding


class WindowScorer:
    """Keep the shared CPU scorer's buffers and failure lifetime, but scope reuse to one request."""

    def __init__(self, resident):
        """Use an independent view so the cached process-wide scorer never retains request data."""
        self._resident = resident
        view = copy(resident)
        view.model = WindowAudio(resident.model)
        self.audio = view.model
        self.score = view.score
        self.visual = resident.visual

    @property
    def failed(self):
        """Read the worker-wide failure latch used by asd_compute.attempt."""
        return self._resident.failed

    @failed.setter
    def failed(self, value):
        """Retire the same backend on failure even after this request ends."""
        self._resident.failed = value


def attach_window_audio(route):
    """Wrap only an already selected, synchronous CPU scorer using the stock FP32 model."""
    import torch
    from voice_studio.vendor.light_asd.Model import ASD_Model
    from voice_studio.workers.asd_compute import DeviceScorer

    scorer = route.scorer
    if (type(scorer) is not DeviceScorer or route.device is not None or scorer.device.type != "cpu"
            or scorer.hybrid or scorer.dtype != torch.float32 or scorer.failed
            or type(scorer.model) is not ASD_Model or scorer.model.training):
        return None
    route.scorer = WindowScorer(scorer)
    return route.scorer.audio
