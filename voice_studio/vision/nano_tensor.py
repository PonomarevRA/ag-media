"""Fixed-width OpenCV NanoDet forwards for the verified Studio export."""

from hashlib import sha256
import os
from pathlib import Path

import cv2
import numpy as np

from voice_studio import inference_pilot
from voice_studio.vision.portable_nano import MODEL_SHA
from voice_studio.vision.scene_objects import DetectorInputScratch, SIDE, primary_views


# Offsets in this exact ONNX serialization only. The first seven are the first
# dim_value of input.1 and six output ValueInfoProto records. The remaining
# positions are the low byte of N in INT64 raw_data for Reshape and Resize.
# A different export or even a different serialization must use scalar OpenCV.

IO_DIMS = (3789083, 3793325, 3793353, 3793381, 3793409, 3793437, 3793465)
SHAPE_DIMS = {
    "440": 3788560, "443": 3788613, "507": 3788658, "510": 3788711,
    "638": 3788756, "641": 3788809, "710": 3788939, "730": 3788984,
    "770": 3789029, "790": 3788865, "793": 3788902,
}


def tensor_width(limit):
    """Use only the requested, supported width within the dynamic vision budget."""
    value = os.getenv("AG_MEDIA_NANODET_BATCH", "1")
    if value not in ("2", "4") or limit < 2:
        return 1
    return 4 if value == "4" and limit >= 4 else 2


def specialize(weights, size):
    """Change N in a private in-memory ONNX copy; no learnable tensors are modified."""
    if size not in (2, 4):
        raise ValueError("Unsupported NanoDet batch")
    path = Path(weights)
    if path.stat().st_size != 3800954:
        raise ValueError("Unknown NanoDet export")
    graph = bytearray(path.read_bytes())
    if sha256(graph).hexdigest() != MODEL_SHA:
        raise ValueError("Unknown NanoDet export")
    for offset in (*IO_DIMS, *SHAPE_DIMS.values()):
        if graph[offset] != 1:
            raise ValueError("Unexpected NanoDet dimension")
        graph[offset] = size
    return cv2.dnn.readNetFromONNX(np.frombuffer(graph, dtype=np.uint8))


class NanoTensor:
    """One private detector and a reusable NCHW buffer per scene lane."""

    def __init__(self, detector, size):
        """Keep the original network intact for short tails and incompatible backends."""
        self.detector = detector
        self.size = size
        self.calls = 0
        self.failed = False
        self.net = None
        self.scratch = DetectorInputScratch()
        self.input = np.empty((size, 3, SIDE, SIDE), dtype=np.float32)

    def forward(self, views):
        """Run one network call for all views and validate every output head."""
        if len(views) != self.size:
            raise ValueError("Incomplete tensor")
        for target, resized in zip(self.input, views):
            h, w = resized.shape[:2]
            self.scratch.prepare(resized, (SIDE - w) // 2, (SIDE - h) // 2, target=target)
        graph = getattr(self.detector, "graph", None)
        if graph and graph.width == self.size:
            heads = graph.infer(self.input, self.detector.reference_heads)
            if heads is None:
                raise ValueError("Failed graph batch")
            self.calls += 1
            return heads
        if self.net is None:
            self.net = specialize(self.detector.weights, self.size)
        self.net.setInput(self.input)
        heads = self.net.forward(self.detector.outputs)
        if len(heads) != 6:
            raise ValueError("Missing NanoDet heads")
        for i, head in enumerate(heads):
            shape = (self.size, (52 >> (i // 2)) ** 2, 32 if i % 2 else 80)
            if head.shape != shape or not np.isfinite(head).all():
                raise ValueError("Invalid NanoDet output")
        self.calls += 1
        return heads

    def prepare(self, entries):
        """Flatten full views and sectors, then restore their ownership and thresholds."""
        outputs = [[] for _ in entries]
        pending = []
        for index, (image, sectors, threshold) in enumerate(entries):
            if image is None or threshold is None:
                continue
            for view in primary_views(image, sectors):
                pending.append((view, threshold, outputs[index]))
                if len(pending) == self.size:
                    self._flush(pending)
                    pending.clear()
        if pending:
            self._flush(pending)
        return outputs

    def _flush(self, pending):
        """Fall back as a whole before publishing a failed batch to the timeline."""
        if not self.failed and len(pending) == self.size:
            try:
                heads = self.forward([view for view, _, _ in pending])
                proposals = []
                for i, (view, threshold, _) in enumerate(pending):
                    slices = [head[i:i+1] for head in heads]
                    graph = getattr(self.detector, "graph", None)
                    data = self.input[i:i+1] if graph and graph.width == self.size else None
                    proposals.append(self.detector.decode_view(slices, view, False, threshold, graph_input=data))
            except (cv2.error, ValueError, OSError, TypeError, IndexError, MemoryError) as error:
                self.net = None
                self.failed = True
                inference_pilot.event("nanodet_fallback", reason=type(error).__name__)
            else:
                for (view, threshold, output), objects in zip(pending, proposals):
                    output.append((view, threshold, objects))
                return
        for view, threshold, output in pending:
            objects = self.detector.detect_resized_view(view, False, minimum_score=threshold)
            output.append((view, threshold, objects))
