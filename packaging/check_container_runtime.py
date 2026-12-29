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
    workspace = Path.cwd()
    os.environ.update(AG_MEMORY_BUDGET_DIR=str(workspace / "budget"),
                      VOICE_STUDIO_DATA=str(workspace / "data"))
    sys.path.insert(0, str(studio))
    from voice_studio import graph_service, inference_pilot
    from voice_studio.app import container_settings
    from voice_studio.core import synthesis_launch

    container_settings.configure(workspace)
    inference_pilot.configure_studio()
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
        container_settings.update(workspace, b'{"enabled":false}')
        container_settings.configure(workspace)
        if synthesis_launch.planner() is not None or planner.plan(graph) != ([0, 5], "local"):
            raise RuntimeError("AG Container opt-out failed")
    print("AG Container", (studio / "ag_container/VERSION").read_text().strip(),
          decision.choice, backend, "opt-out OK")


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve())
