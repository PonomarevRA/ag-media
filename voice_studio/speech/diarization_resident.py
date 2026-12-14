"""One reusable Pyannote + ERes2Net pipeline behind the bounded speaker transport."""

import atexit
import os
from pathlib import Path
import sys
from threading import Lock

from voice_studio.core.worker_process import worker_command
from voice_studio.inference_pilot import event, idle_seconds
from voice_studio.speech.embedding_protocol import file_signature
from voice_studio.speech.embedding_worker import EmbeddingWorker


class DiarizationWorker(EmbeddingWorker):
    """Reuse the speaker subprocess protocol without retaining any speaker labels."""

    def __init__(self):
        """Keep diarization in a separate native process from profile embeddings."""
        command = worker_command(sys.executable, "voice_studio.speech.diarization_resident")
        super().__init__(command, idle_seconds=idle_seconds())

    def turns(self, wav, segmentation, embedding, count, threshold, threads, timeout):
        """Send the resolved paths and both artifact signatures for this recording."""
        identity = {"threads": threads, "segmentation": file_signature(segmentation),
                    "embedding": file_signature(embedding)}
        request = {"wav": str(Path(wav).resolve()), "identity": identity,
                   "segmentation": str(segmentation), "embedding": str(embedding),
                   "count": count, "threshold": threshold}
        result = self._submit(request, timeout)
        stats = self.stats()
        event("diarization_request", pid=stats["pid"], threads=threads, model_loads=stats["model_loads"])
        return result

    def _decode(self, value, request):
        """Require complete ordered nonempty intervals and positive local IDs."""
        turns = value.get("turns")
        if not isinstance(turns, list):
            raise ValueError("Invalid diarization result")
        last = 0
        for row in turns:
            if not isinstance(row, dict):
                raise ValueError("Malformed speaker turn")
            start, end, number = row.get("startMs"), row.get("endMs"), row.get("speaker")
            if (type(start) is not int or type(end) is not int or type(number) is not int
                    or not last <= start < end or number <= 0):
                raise ValueError("Invalid speaker turn")
            last = start
        return turns


def check_artifacts(request):
    """Reject model replacement before loading or before publishing an inference."""
    for name in ("segmentation", "embedding"):
        path = Path(request[name])
        if not path.is_absolute() or file_signature(path) != request["identity"][name]:
            raise ValueError("Diarization model changed during inference")


class NativeSession:
    """Own only model state. Per-recording turns and speaker IDs are never cached."""

    def __init__(self):
        """Defer loading both ONNX models until the first request."""
        self.model = self.key = self.clustering = None
        self.loads = 0

    def prepare(self, request):
        """Reload changed weights or budgets; adjust only the clustering options in place."""
        import sherpa_onnx as sherpa
        from voice_studio.speech.speaker_diarization import native_config

        segmentation, embedding = request["segmentation"], request["embedding"]
        threads = request["identity"]["threads"]
        if type(threads) is not int or threads not in (1, 2):
            raise ValueError("Invalid diarization thread count")
        key = (segmentation, embedding, request["identity"])
        clustering = (request["count"], request["threshold"])
        if self.key == key and self.clustering == clustering:
            return
        config = native_config(segmentation, embedding, threads, *clustering)
        if self.key == key and hasattr(self.model, "set_config"):
            self.model.set_config(config)
        else:
            self.model = None
            self.model = sherpa.OfflineSpeakerDiarization(config)
            self.loads += 1
        self.key, self.clustering = key, clustering

    def execute(self, request):
        """Execute one independent file and report cumulative native model loads."""
        from voice_studio.speech.speaker_diarization import infer_turns

        check_artifacts(request)
        self.prepare(request)
        turns = infer_turns(request["wav"], self.model)
        check_artifacts(request)
        return {"id": request["id"], "turns": turns, "model_loads": self.loads}


_LOCK = Lock()
_OWNER = os.getpid()
_WORKER = None


def get_worker():
    """Create the local transport lazily and never use a fork parent's child."""
    global _OWNER, _WORKER
    with _LOCK:
        if _WORKER is None or _OWNER != os.getpid():
            _WORKER = DiarizationWorker()
            _OWNER = os.getpid()
        return _WORKER


def close_worker():
    """Release managed resources without creating an unused worker."""
    if _WORKER is not None and _OWNER == os.getpid():
        _WORKER.close()


def worker_stats():
    """Expose counters and PID only, excluding paths, model identity and raw stderr."""
    keys = ("pid", "starts", "model_loads", "requests")
    if _WORKER is not None and _OWNER == os.getpid():
        stats = _WORKER.stats()
        return {key: stats[key] for key in keys}
    return dict(pid=None, starts=0, model_loads=0, requests=0)


if __name__ == "__main__":
    from voice_studio.speech.embedding_worker_server import serve
    serve(session=NativeSession())
else:
    atexit.register(close_worker)
