"""Private ag-container SDK service for trusted, numeric Studio plans on POSIX."""
from contextlib import closing
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

STUDIO = Path(__file__).resolve().parents[1]
PLANNER_MIB = 96


def sdk_root():
    """Resolve the SDK on the host. The isolated child sets up its own path in main()."""
    from voice_studio.core import container_sdk
    return container_sdk.sdk_root()


class ResidentPlanner:
    """Own a private endpoint per planner, separate from audio and OCR queues."""

    def __init__(self):
        """Require an identifiable SDK and keep the Unix socket path short on macOS."""
        from voice_studio.core import container_sdk

        root = sdk_root()
        if root is None:
            raise OSError("ag-container SDK unavailable")
        resident = container_sdk.component(root, "resident")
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
    from voice_studio.core import memory_budget
    from voice_studio.task_graph import MAX_LINE, schedule

    def plan(payload):
        """Schedule a size-limited JSON graph without filenames or callbacks."""
        if not payload or len(payload) > MAX_LINE:
            raise ValueError("Invalid planner message size")
        starts = schedule(json.loads(payload))
        return json.dumps([os.getpid(), starts], separators=(",", ":")).encode()

    # The detached process owns its lease across reconnects until idle retirement.
    with memory_budget.reserve(PLANNER_MIB):
        serve(Path(directory), plan, idle_seconds=5)


if __name__ == "__main__":
    main()
