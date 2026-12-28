"""Share immutable image planes across a job's early and final scene workers."""

from hashlib import sha256
import os
from pathlib import Path
import shutil
from threading import Lock

from voice_studio.core import container_sdk
from voice_studio.inference_pilot import enabled, event

SLOT = 8 << 20
DIRECTORY = ".bgr-pages"
SLOTS = 96


def open_pages(folder):
    """Keep the store under the job's scratch directory and reserve space for other tasks."""
    if not container_sdk.allowed() or not enabled() or os.getenv("AG_DAG_PAGES") != "1" or os.name != "posix":
        return None
    try:
        from ag_container.frame_pages import FramePages
        directory = Path(folder) / DIRECTORY
        free = shutil.disk_usage(folder).free
        # A changing scratch budget only limits new writes. Published addresses
        # must remain identical for other processes and for the resolved batch.
        writable = max(0, min(SLOTS, (free - (4 << 30)) // (16 * SLOT)))
        if writable >= 4 or directory.is_dir():
            return Pages(FramePages(directory, SLOTS, SLOTS * SLOT), writable)
    except (ImportError, OSError, ValueError):
        pass
    return None


def inherit_pages(previous, current):
    """Link ready planes only. Source digest validation survives JPEG renumbering."""
    if not container_sdk.allowed() or not enabled() or os.getenv("AG_DAG_PAGES") != "1":
        return
    prior = previous / DIRECTORY
    if not prior.is_dir():
        return
    target = current / DIRECTORY
    try:
        target.mkdir(mode=0o700)
        for path in prior.glob("*.bgr"):
            if path.stem.isdecimal() and not path.is_symlink():
                os.link(path, target / path.name)
    except OSError:
        # Unavailable scratch or cross-device links only cost a subsequent decode.
        return


class Pages:
    """Bind exact JPEG bytes and the decoder version to one completed BGR decode."""

    def __init__(self, store, writable):
        """Keep counters local to a single model worker."""
        self.store = store
        self.writable = writable
        self.lock = Lock()
        self.mapped = self.published = self.saved = 0

    def decode(self, path, cv2):
        """Decode the exact JPEG used for lookup. Colliding slots are never replaced."""
        import numpy as np

        try:
            data = path.read_bytes()
        except OSError:
            return cv2.imread(str(path))
        if not data:
            return None
        key = sha256(data).digest() + cv2.__version__.encode()
        slot = int.from_bytes(key[:4], "little") % self.store.slots
        try:
            shared = self.store.read(slot, key)
            if shared is not None:
                with self.lock:
                    self.mapped += 1
                    self.saved += shared.nbytes
                return shared
        except (ValueError, OSError, MemoryError):
            return cv2.imread(str(path))
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is not None and slot < self.writable:
            try:
                if self.store.publish(slot, key, image):
                    with self.lock:
                        self.published += 1
            except OSError:
                pass
        return image

    def report(self):
        """Separate real mmap reuse from ordinary in-process cache hits."""
        event("frame_pages", mapped=self.mapped, published=self.published, view_bytes=self.saved,
              slots=self.store.slots, writable=self.writable)
