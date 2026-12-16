"""Studio client for a private local NanoDet device queue."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from threading import local

from voice_studio import inference_pilot
from voice_studio.core.worker_process import worker_command
from voice_studio.vision.nano_service import MODEL_SHA, encode_views
from voice_studio.vision.scene_objects import SIDE, primary_views, project_candidates


class ResidentGPU:
    """Reuse one service across scene workers, keeping tracking and CPU retries local."""

    def __init__(self, detector, size, width, directory, *, hybrid=False):
        """A fresh connection resets the temporal frontier before the first batch."""
        from ag_container.resident import connect_or_start
        weights = Path(detector.weights).resolve()
        if inference_pilot.digest(weights) != MODEL_SHA or not 1 <= size <= 8:
            raise ValueError("Unknown NanoDet profile")
        command = worker_command(sys.executable, "voice_studio.vision.nano_service", directory, weights)
        self.client = connect_or_start(directory, command)
        try:
            self.info = json.loads(self.client.request(b"hybrid" if hybrid else b"full"))
            if self.info["model"] != MODEL_SHA or self.info["backend"] not in ("mps", "cuda"):
                raise ValueError("Incompatible service")
            self.backend = self.info["backend"]
            self.pool = ThreadPoolExecutor(max_workers=width, thread_name_prefix="resident-decode")
        except BaseException:
            self.client.close()
            raise
        self.size = size
        self.base = detector
        self.state = local()
        self.calls = self.retries = self.sent = self.received = 0

    def close(self):
        """Release the queue while allowing the model to serve the next Studio upload."""
        self.pool.shutdown(cancel_futures=True)
        try:
            self.info.update(json.loads(self.client.request(b"end")))
        except (OSError, ValueError, TypeError) as exc:
            self.info["close_error"] = type(exc).__name__
        finally:
            self.client.close()
        self.info.update(sent=self.sent, received=self.received)

    def _decode(self, job):
        """Repeat the original OpenCV forward only at uncertain numerical boundaries."""
        (index, view, threshold), response = job
        boxes, scores, classes, unsafe, *flags = response
        if flags and (len(flags) != 1 or flags[0] is not True or unsafe or len(boxes) > 20):
            raise ValueError("Invalid NanoDet suppression flag")
        retries = 0

        def retry():
            """Rebuild the same normalized pixels on the private reference lane."""
            nonlocal retries
            retries += 1
            if not hasattr(self.state, "model"):
                self.state.model = self.base.fork()
            detector = self.state.model
            h, w = view.shape[:2]
            data = detector.input_scratch().prepare(view, (SIDE-w)//2, (SIDE-h)//2)
            return detector.decode_view(detector.reference_heads(data), view, False, threshold)

        if unsafe:
            hits = retry()
        else:
            hits = project_candidates(boxes, scores, classes, view, threshold, retry, selected=bool(flags))
        return index, (view, threshold, hits), retries

    def __call__(self, entries):
        """Batch independent views and restore both frame order and within-frame tile order."""
        prepared = [[] for _ in entries]
        views = []
        for i, (image, sectors, threshold) in enumerate(entries):
            if threshold is not None:
                for view in primary_views(image, sectors):
                    views.append((i, view, threshold))
        for start in range(0, len(views), self.size):
            group = views[start:start+self.size]
            message = encode_views(group)
            response = self.client.request(message)
            self.sent += len(message)
            self.received += len(response)
            self.calls += 1
            rows = json.loads(response)
            if len(rows) != len(group):
                raise ValueError("Invalid number of NanoDet predictions")
            for index, result, retries in self.pool.map(self._decode, zip(group, rows, strict=True)):
                prepared[index].append(result)
                self.retries += retries
        return prepared
