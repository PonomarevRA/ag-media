"""Share one short private socket path between isolated workers of a Studio server."""
import tempfile
from threading import Lock

MODES = ("resident-gpu", "resident-hybrid", "resident-auto")
_directory = None
_lock = Lock()


def server_directory():
    """Allocate lazily without importing vision or GPU dependencies into the HTTP server."""
    global _directory
    with _lock:
        if _directory is None:
            _directory = tempfile.TemporaryDirectory(prefix="ag-nano-", dir="/tmp")
        return _directory.name
