"""Adapt the upload's existing concurrency gates to a common resource graph."""
from contextlib import contextmanager
from contextvars import ContextVar
import os
from time import perf_counter

from voice_studio import flow_schedule, inference_pilot as policy
from voice_studio.core.analysis_cancel import check_cancelled
from voice_studio.graph_service import PLANNER
from voice_studio.model_manager import MANAGER

_SCENE_PLANNERS = {"ag-container-open", "ag-container-resident"}
_ACTIVE = ContextVar("media_graph_budget", default=None)
_CONTAINER_SCENE = ContextVar("container_scene_admitted", default=False)


def container_scene_admitted():
    """Enable overlap only after the open or resident planner admitted a scene."""
    return _CONTAINER_SCENE.get()


def device_graph(phase, tasks, plan):
    """Reserve a separate lane for an explicit encoder experiment, preserving CPU fallback costs."""
    from voice_studio.device_trials import requirements

    capacity = [plan.threads, plan.resident_mib, int(plan.gpu)]
    if os.getenv("AG_MEDIA_DEVICE_GRAPH") != "1" or not policy.enabled():
        return capacity, tasks
    # Reservation is conservative. A Core ML execution plan alone cannot certify
    # that the encoder actually used the NPU. Validate that after the run.
    from voice_studio.speech import encoder_probe
    probe = encoder_probe.requested()
    capacity.append(int(probe))
    speech = {"decode-speech": 1, "speech-scene": 0}.get(phase)
    costs = []
    for index, ((threads, memory, gpu), duration) in enumerate(tasks):
        device = "gpu" if gpu else "cpu"
        if probe and index == speech and not gpu:
            device = "npu"
        costs.append((requirements(device, threads, memory), duration))
    policy.event("device_graph", phase=phase, slots=capacity, costs=[cost for cost, _ in costs])
    return capacity, costs


@contextmanager
def dispatch_upload(active):
    """Apply graph decisions only to eligible uploads and their own context copies."""
    token = _ACTIVE.set(active and flow_schedule.enabled() and os.getenv("AG_MEDIA_DAG", "1") == "1")
    scene_token = _CONTAINER_SCENE.set(False)
    try:
        yield
    finally:
        _CONTAINER_SCENE.reset(scene_token)
        _ACTIVE.reset(token)


def admit_group(phase, tasks):
    """Admit a fan-out only if every sibling can start together within the current budget.

    Task costs are conservative scheduling hints in CPU slots, MiB and GPU lanes.
    A rejected fan-out retains Studio's sequential implementation of each operation.
    """
    if phase == "speech-scene":
        _CONTAINER_SCENE.set(False)
    if not _ACTIVE.get():
        return True
    check_cancelled()
    plan = MANAGER.plan()
    capacity, tasks = device_graph(phase, tasks, plan)
    if not plan.overlap or any(any(x > y for x, y in zip(costs, capacity)) for costs, _ in tasks):
        policy.event("graph_phase", phase=phase, parallel=False, backend="budget")
        return False
    nodes = [[[], costs, ms] for costs, ms in tasks]
    # The join cannot run until the last sibling has finished.
    nodes.append([list(range(len(tasks))), [0] * len(capacity), 1])
    start = perf_counter()
    slots, backend = PLANNER.plan([capacity, nodes])
    parallel = all(stamp == 0 for stamp in slots[:-1])
    policy.event("graph_phase", phase=phase, backend=backend, parallel=parallel,
                 elapsed_us=round((perf_counter() - start) * 1e6), threads=capacity[0], memory=capacity[1])
    if phase == "speech-scene" and parallel and backend.removesuffix("-cache") in _SCENE_PLANNERS:
        _CONTAINER_SCENE.set(True)
    return parallel


# Shared estimates for the admission plan and the decision to add a late lane.
SCENE_MS = 18000
GEOMETRY_MS = 9500


def geometry_limit(width):
    """Fit geometry beside scene and reserve capacity for a still-active pose worker."""
    if not width or not _ACTIVE.get():
        return width
    for lanes in range(width, 0, -1):
        if admit_group("geometry", [([8, 3072, 0], SCENE_MS), ([lanes * 2, lanes * 512, 0], GEOMETRY_MS)]):
            return lanes
    return 0


def graph_active():
    """Expose only the current upload's opt-in state, including nested worker contexts."""
    return bool(_ACTIVE.get())
