"""Bound exact PP-OCRv5 detector reuse to one continuous sequence in one worker."""

from pathlib import Path

import numpy as np


def buffer_pool():
    """Use only the open worker shipped with this application or its source tree."""
    root = Path(__file__).resolve().parents[2]
    if (root / "ag_container/VERSION").is_file():
        from ag_container import buffer_pool as worker
        directory = root / "ag_container"
    else:
        from workers.ag_container import buffer_pool as worker
        directory = root / "workers/ag_container"
    if Path(worker.__file__).resolve() != directory / "buffer_pool.py":
        raise ImportError("Unexpected OCR buffer provider")
    return worker.BufferPool(max_bytes=8 * 1024 * 1024)


class DetectorCache:
    """Own one input and output pair. Never interpolate changes in text."""

    def __init__(self, session, limit=16 * 1024 * 1024):
        """Bind the cache to the worker's detector and cap retained bytes."""
        self.session = session
        self.limit = limit
        self.reset()

    def reset(self):
        """Discard both arrays at cuts, seeks and changes of region or stream."""
        self.tensor = None
        self.output = None
        self.stats = {"mode": "empty"}

    def run(self, tensor):
        """Refresh changed inputs using the full model and isolate mutable results."""
        if (self.tensor is not None and self.tensor.dtype == tensor.dtype
                and np.array_equal(self.tensor, tensor)):
            self.stats = {"mode": "reuse"}
            return self.output.copy()
        self.reset()
        output = self.session(tensor)
        retained = tensor.nbytes + output.nbytes
        if retained <= self.limit:
            self.tensor = tensor.copy()
            self.output = output.copy()
            self.stats = {"mode": "full", "bytes": retained}
        else:
            self.stats = {"mode": "bypass"}
        return output
