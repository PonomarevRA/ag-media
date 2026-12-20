"""Thread-safe, in-memory view of the current interactive checkpoint import."""

from threading import Lock

from voice_studio.mod_api import mod_operation
from .errors import ModError
from .schema import identifier


class ImportProgress:
    """Expose only a validated package ID and byte counters to polling clients."""

    def __init__(self):
        """Keep the status lock independent of the ongoing file transfer."""
        self._lock = Lock()
        self._id = None
        self._received = 0
        self._total = None

    def read(self):
        """Return a detached snapshot. An unknown total stays null during streaming."""
        with self._lock:
            return {"active": self._id is not None, "id": self._id,
                    "received": self._received, "total": self._total}

    def _update(self, received, total):
        """Publish a consistent pair of byte counters without retaining request data."""
        with self._lock:
            self._received = received
            self._total = total

    def run(self, data):
        """Return the normal install result and restore idle status even on interruption."""
        if not isinstance(data, dict):
            raise ModError("Mod request must be an object.")
        mod_id = identifier(data.get("id"), "mod id")
        with self._lock:
            if self._id is not None:
                raise ModError("A checkpoint import is already running")
            self._id = mod_id
        try:
            return mod_operation("install", data, progress=self._update)
        finally:
            with self._lock:
                self._id = None
                self._received = 0
                self._total = None
