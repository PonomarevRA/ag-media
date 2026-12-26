"""Private ag-container SDK service for trusted, numeric Studio plans on POSIX."""
from contextlib import closing
from functools import lru_cache
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

STUDIO = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=1)
def sdk_root():
    """Prefer the bundled worker SDK, then an explicit external SDK directory."""
    for root in (STUDIO, Path(os.getenv("AG_CONTAINER_SDK", ""))):
        package = root / "ag_container"
        if root.is_absolute() and (package / "resident.py").is_file() and (package / "__init__.py").is_file():
            return root.resolve()
    return None


class ResidentPlanner:
    """Own a private endpoint per planner, separate from audio and OCR queues."""

    def __init__(self):
        """Require an identifiable SDK and keep the Unix socket path short on macOS."""
        root = sdk_root()
        if root is None:
            raise OSError("ag-container SDK unavailable")
        from ag_container import resident
        if Path(resident.__file__).resolve() != root / "ag_container/resident.py":
            raise ImportError("Unexpected ag-container SDK location")
        self._connect = resident.connect_or_start
        self._directory = TemporaryDirectory(prefix="ag-plan-", dir="/tmp")
        self._path = Path(self._directory.name)
        self._command = [sys.executable, "-I", "-B", "-S", str(Path(__file__).resolve()),
                         str(root), str(self._path)]
        self._pid = None

    def request(self, payload):
        """Use a fresh connection so the worker can retire and restart after idle periods."""
        with closing(self._connect(self._path, self._command, timeout=1.5)) as client:
            answer = client.request(payload, timeout=.75)
        if len(answer) > 4096:
            raise ValueError("Oversized planner response")
        pair = json.loads(answer)
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("Invalid planner response")
        pid, starts = pair
        if type(pid) is not int or pid <= 0:
            raise ValueError("Invalid planner identity")
        cold = self._pid != pid
        self._pid = pid
        return starts, pid, cold

    def close(self):
        """Unlink this endpoint. Its detached SDK worker has a bounded idle lifetime."""
        self._directory.cleanup()


def main():
    """Load only the fixed Studio scheduler and SDK in an isolated interpreter."""
    root, directory = sys.argv[1:]
    sys.path[:0] = [str(STUDIO), root]
    from ag_container.resident import serve
    from voice_studio.task_graph import MAX_LINE, schedule

    def plan(payload):
        """Schedule a size-limited JSON graph without filenames or callbacks."""
        if not payload or len(payload) > MAX_LINE:
            raise ValueError("Invalid planner message size")
        starts = schedule(json.loads(payload))
        return json.dumps([os.getpid(), starts], separators=(",", ":")).encode()

    serve(Path(directory), plan, idle_seconds=5)


if __name__ == "__main__":
    main()
