"""Own and validate the private POSIX directory shared by a Studio and its workers."""
import os
from pathlib import Path
import stat
import tempfile
from threading import Lock

ROOT_ENV = "AG_MEDIA_SERVICE_ROOT"
_owner = None
_lock = Lock()


def require_private(path):
    """Reject foreign, group-readable and symlinked endpoints before starting a worker."""
    if not path.is_absolute():
        raise ValueError("Expected an absolute service directory")
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError("Expected a private service directory")
    return path


def root(env):
    """Only the server owns cleanup. Its workers inherit the same private parent."""
    global _owner
    if ROOT_ENV in env:
        return require_private(Path(env[ROOT_ENV]))
    with _lock:
        if _owner is None:
            _owner = tempfile.TemporaryDirectory(prefix="ag-media-", dir="/tmp")
        return require_private(Path(_owner.name))
