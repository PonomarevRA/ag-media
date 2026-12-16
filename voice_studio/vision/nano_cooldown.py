"""Short-lived CPU decisions only. A cached value can never authorize GPU execution."""
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import time

from voice_studio import inference_pilot as pilot


def signature(detector, width, size):
    """Separate machines, model revisions, CPU concurrency and GPU batch capacity."""
    return [1, pilot.host(), pilot.digest(Path(detector.weights)), width, size]


def cooling(key, frames):
    """Avoid repeated setup for a comparable short scene on this device for 15 minutes."""
    try:
        path = pilot.home() / "nano-cooldown.json"
        if path.stat().st_size > 2048:
            return False
        record = json.loads(path.read_text())
        if record["key"] != key or not 0 <= time() - record["at"] < 900:
            return False
        previous = record["frames"]
        return previous * .5 <= frames <= previous * 1.25
    except (OSError, KeyError, TypeError, ValueError, OverflowError):
        return False


def save(key, frames):
    """Atomically replace a single local hint, without persisting media or paths."""
    root = pilot.home()
    tmp = None
    try:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=root, mode="w", delete=False) as handle:
            tmp = Path(handle.name)
            json.dump(dict(key=key, frames=frames, at=time()), handle)
        os.replace(tmp, root / "nano-cooldown.json")
    except OSError:
        if tmp is not None:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
