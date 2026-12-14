"""Dense YuNet inference on actual NCHW batches with OpenCV-compatible decoding."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
import os
from pathlib import Path
import subprocess
from threading import local

from time import perf_counter
from voice_studio import flow_native
from voice_studio import inference_pilot as policy

import cv2
import numpy as np

STRIDES = (8, 16, 32)
HEADS = {"cls": 1, "obj": 1, "bbox": 4, "kps": 10}
NAMES = [f"{head}_{stride}" for head in HEADS for stride in STRIDES]
SCORE = .78
YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"


def native_expf():
    """Match OpenCV's native float32 exponential, avoiding double-rounding drift."""
    try:
        exponential = ctypes.CDLL(None).expf
    except (OSError, AttributeError):
        return None
    exponential.argtypes = [ctypes.c_float]
    exponential.restype = ctypes.c_float
    return exponential


EXPF = native_expf()


def split_heads(outputs, shape):
    """Restore the sample axis flattened by YuNet's fixed leading reshape."""
    n, _, height, width = shape
    if len(outputs) != len(NAMES):
        raise ValueError("Unexpected YuNet outputs")
    heads = {}
    for name, output in zip(NAMES, outputs):
        head, suffix = name.split("_")
        stride = int(suffix)
        cells = (width // stride) * (height // stride)
        channels = HEADS[head]
        if output.shape not in ((1, n * cells, channels), (n, cells, channels)):
            raise ValueError("YuNet tensor has incompatible dimensions")
        if output.dtype != np.float32 or not np.isfinite(output).all():
            raise ValueError("Invalid YuNet activation")
        heads[head, stride] = output.reshape(n, cells, channels)
    return heads


def decode(heads, index, width):
    """Decode every qualifying anchor in stride order and run per-frame suppression."""
    rows = []
    for stride in STRIDES:
        classes = np.clip(heads["cls", stride][index, :, 0], 0, 1)
        objects = np.clip(heads["obj", stride][index, :, 0], 0, 1)
        scores = np.sqrt(classes * objects)
        for anchor in np.flatnonzero(scores >= SCORE):
            y, x = divmod(int(anchor), width // stride)
            offset = np.array([x, y], np.float32)
            box = heads["bbox", stride][index, anchor]
            row = np.empty(15, np.float32)
            row[2:4] = (EXPF(box[2]), EXPF(box[3]))
            row[2:4] *= stride
            row[:2] = (offset + box[:2]) * stride - row[2:4] * .5
            points = heads["kps", stride][index, anchor].reshape(5, 2)
            row[4:14] = ((points + offset) * stride).ravel()
            row[14] = scores[anchor]
            rows.append(row)
    if not rows:
        return None
    faces = np.stack(rows)
    if len(rows) == 1:
        return faces
    keep = cv2.dnn.NMSBoxes(faces[:, :4].astype(np.int32).tolist(), faces[:, 14].tolist(),
                            SCORE, .30, top_k=500)
    return faces[np.asarray(keep, dtype=np.intp).ravel()] if len(keep) else None


class YuNetTensor:
    """Own one OpenCV network and reusable BGR planes per inference lane."""

    def __init__(self, path, width):
        """Allocate image storage lazily once the padded dimensions are known."""
        self.flow = None
        if flow_native.builtin(path, "yunet.onnx"):
            self.flow = flow_native.Counters("yunet.onnx", "opencv", "tensor-batches")
            flow_native.finalize(self, self.flow.flush)
        self.net = cv2.dnn.readNet(str(path))
        self.width = width
        self.blob = None

    def detect(self, images):
        """Pad right and bottom to stride 32 without stretching the image."""
        if not 0 < len(images) <= self.width:
            raise ValueError("Invalid YuNet batch size")
        height, width, _ = images[0].shape
        shape = (self.width, 3, (height + 31) // 32 * 32, (width + 31) // 32 * 32)
        if self.blob is None or self.blob.shape != shape or self.size != (height, width):
            self.size = (height, width)
            self.blob = np.zeros(shape, np.float32)
        blob = self.blob[:len(images)]
        for slot, image in zip(blob, images):
            if image.dtype != np.uint8 or image.shape != (height, width, 3):
                raise ValueError("Expected homogeneous BGR frames")
            slot[:, :height, :width] = image.transpose(2, 0, 1)
        if self.flow:
            start = perf_counter()
        self.net.setInput(blob)
        heads = split_heads(self.net.forward(NAMES), blob.shape)
        rows = [decode(heads, i, blob.shape[-1]) for i in range(len(images))]
        if self.flow:
            self.flow.add(start, False)
        return rows


def selected_width(path, workers, size):
    """Use only the qualified network and a measured host profile or explicit trial."""
    mode = os.getenv("AG_MEDIA_YUNET_TENSOR", "auto")
    if mode not in ("1", "auto") or not path or EXPF is None or workers < 2:
        return 0
    try:
        if policy.digest(Path(path)) != YUNET_SHA256:
            return 0
        if mode == "1":
            return min(4, workers)
        profile = json.loads((policy.home() / "yunet.json").read_text())
        if (profile["host"] != policy.host() or profile["cv"] != cv2.__version__
                or profile["weights"] != YUNET_SHA256 or profile["schema"] != 1):
            return 0
        key = f"{size[0]}x{size[1]}-{workers}"
        width = profile["widths"][key]
        if type(width) is int and 2 <= width <= min(4, workers):
            return width
    except (OSError, KeyError, TypeError, ValueError, subprocess.SubprocessError):
        pass
    return 0


def unique_groups(source, width):
    """Reuse exact same-shot pixels even when a run crosses a batch boundary."""
    previous = None
    samples, images = [], []
    for sample in source:
        image = sample.color
        same = (previous is not None and not sample.cut and previous.shape == image.shape
                and cv2.norm(previous, image, cv2.NORM_INF) == 0)
        if not same:
            images.append(image)
        # Slot -1 reuses the previous group's final result in the ordered consumer.
        samples.append((sample, len(images) - 1))
        previous = image
        if len(images) == width or len(samples) >= 2 * width:
            yield samples, images
            samples, images = [], []
    if samples:
        yield samples, images


def tensor_detections(source, path, create, *, workers, width):
    """Queue bounded independent batches. Keep exact source order and retry failed groups."""
    state = local()
    pending = deque()
    groups = unique_groups(source, width)
    calls = retries = frames = repeats = 0
    previous = None

    def detect(images):
        """Verify one native result on each lane and disable a failing network."""
        if not images:
            return [], None
        try:
            if not hasattr(state, "net"):
                state.net = YuNetTensor(path, width)
                state.checked = False
            if state.net is not None:
                rows = state.net.detect(images)
                if state.checked:
                    return rows, True
                reference = create()
                index = next((i for i, row in enumerate(rows) if row is not None), 0)
                if np.array_equal(rows[index], reference.detect(images[index])[1]):
                    state.checked = True
                    return rows, True
                state.net = None
        except (cv2.error, ValueError, OSError, ArithmeticError, MemoryError):
            state.net = None
        fallback = create()
        return [fallback.detect(image)[1] for image in images], False

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="yunet-tensor") as pool:
        try:
            while True:
                while len(pending) < workers + 1:
                    samples, images = next(groups, (None, None))
                    if not samples:
                        break
                    repeats += len(samples) - len(images)
                    pending.append((samples, pool.submit(detect, images)))
                if not pending:
                    break
                group, work = pending.popleft()
                rows, tensor = work.result()
                calls += int(tensor is True)
                retries += int(tensor is False)
                frames += len(group)
                for sample, index in group:
                    if index >= 0:
                        previous = rows[index]
                    yield sample, None if previous is None else previous.copy(), True
        finally:
            for _, future in pending:
                future.cancel()
    policy.event("yunet_tensor", workers=workers, width=width, batches=calls,
                 fallback=retries, frames=frames, identical=repeats)
