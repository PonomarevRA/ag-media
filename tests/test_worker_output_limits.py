"""Exercise live protocol pipes with no newline and no EOF at the output boundary."""

from subprocess import Popen
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from voice_studio.mods.execution import MAX_OUTPUT, ModExecutionError, execute


WORKER = b"""
import json
import os
import time

def run(payload, settings):
    size = payload['size']
    if payload['exact']:
        size -= len(json.dumps({'ok': True, 'result': {}}).encode())
    else:
        os.write(1, b' ')
    while size:
        size -= os.write(2, b'x' * min(size, 65536))
    if not payload['exact']:
        time.sleep(30)
    return {}
"""


@pytest.mark.parametrize("limit", [1024, MAX_OUTPUT])
@pytest.mark.parametrize("exact", [True, False])
def test_combined_boundary_with_open_pipes(limit, exact):
    """Permit the exact envelope, then detect one extra byte before the worker exits."""
    spawned = []

    def spawn(*args, **kwargs):
        """Keep the actual process handle to check reaping and resource cleanup."""
        process = Popen(*args, **kwargs)
        spawned.append(process)
        return process

    package = SimpleNamespace(assets={"provider.py": WORKER})
    capability = {"id": "speech.asr", "entrypoint": "provider.py:run"}
    payload = {"size": limit, "exact": exact}
    with patch("voice_studio.mods.execution.subprocess.Popen", side_effect=spawn):
        if exact:
            assert execute(package, capability, payload, {}, timeout=5, output_limit=limit) == {}
        else:
            started = monotonic()
            with pytest.raises(ModExecutionError, match="combined output limit"):
                execute(package, capability, payload, {}, timeout=5, output_limit=limit)
            assert monotonic() - started < 5
    assert len(spawned) == 1
    child = spawned[0]
    assert child.poll() is not None
    assert child.stdout.closed and child.stderr.closed and child.stdin.closed
