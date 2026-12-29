"""Prove the staged Studio can use its own workers without the standalone app or any other SDK."""
from contextlib import closing
import os
from pathlib import Path
import sys


def check(studio):
    """Exercise real model selection and IPC, then the workspace opt-out."""
    for key in list(os.environ):
        if key.startswith(("AG_CONTAINER_", "AG_MEDIA_")):
            del os.environ[key]
    os.environ.update(AG_MEDIA_USE_CONTAINER="1", AG_MEDIA_PILOT="1",
                      AG_MEMORY_BUDGET_DIR=str(Path.cwd() / "budget"))
    sys.path.insert(0, str(studio))
    from voice_studio import graph_service
    from voice_studio.core import container_sdk, synthesis_launch

    sdk = synthesis_launch.planner()
    if not sdk or Path(sdk.__file__).parent != studio / "ag_container":
        raise RuntimeError("The staged launch planner was not selected")
    choices = [sdk.Candidate("full", "engine-check", 1024, 32),
               sdk.Candidate("staged", "engine-check", 128, 32)]
    decision = sdk.select("engine-check", choices, available_mib=256, weight_limit_mib=200)
    if decision.choice != "staged":
        raise RuntimeError("AG Container did not enforce the weight budget")
    graph = [[1, 128, 0], [[[], [1, 32, 0], 5], [[0], [1, 32, 0], 3]]]
    expected = "ag-container-resident" if os.name == "posix" else "ag-container-open"
    with closing(graph_service.Planner()) as planner:
        starts, backend = planner.plan(graph)
        if starts != [0, 5] or backend != expected:
            raise RuntimeError(f"Planner activation failed: {backend}")
        os.environ["AG_MEDIA_USE_CONTAINER"] = "0"
        container_sdk.sdk_root.cache_clear()
        if synthesis_launch.planner() is not None or planner.plan(graph) != ([0, 5], "local"):
            raise RuntimeError("AG Container opt-out failed")
    print("AG Container", (studio / "ag_container/VERSION").read_text().strip(),
          decision.choice, backend, "opt-out OK")


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve())
