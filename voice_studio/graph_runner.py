"""Execute registered Studio tasks without passing model inputs or callbacks to the planner."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from time import perf_counter
from typing import Callable

from voice_studio import inference_pilot as policy
from voice_studio.core.analysis_cancel import check_cancelled
from voice_studio.graph_service import PLANNER
from voice_studio.mod_runtime import submit_with_context


@dataclass(frozen=True)
class Task:
    """A trusted local operation consuming the results of its named predecessors."""
    name: str
    parents: tuple[str, ...]
    resources: tuple[int, int, int] | tuple[int, int, int, int]
    estimate_ms: int
    invoke: Callable


def compile_graph(tasks, capacity):
    """Assign local indices and omit names and callables from the wire representation."""
    indices = {}
    nodes = []
    for task in tasks:
        if not task.name or task.name in indices or not callable(task.invoke):
            raise ValueError("missing or duplicate operation")
        if any(parent not in indices for parent in task.parents):
            raise ValueError("missing dependency or cycle")
        nodes.append([[indices[p] for p in task.parents], list(task.resources), task.estimate_ms])
        indices[task.name] = len(indices)
    return [list(capacity), nodes]


def execute(tasks, capacity, *, workers=4, phase="custom"):
    """Use planned start order, then release real budgets only when each future completes."""
    tasks = tuple(tasks)
    graph = compile_graph(tasks, capacity)
    started = perf_counter()
    starts, backend = PLANNER.plan(graph)
    policy.event("graph_phase", phase=phase, backend=backend, parallel=starts.count(0) > 1,
                 elapsed_us=round((perf_counter() - started) * 1e6), threads=capacity[0], memory=capacity[1])
    pending = sorted(range(len(tasks)), key=starts.__getitem__)
    free = list(capacity)
    results = {}
    running = {}
    if type(workers) is not int or not 1 <= workers <= 32:
        raise ValueError("invalid executor size")
    with ThreadPoolExecutor(max_workers=min(workers, len(tasks)), thread_name_prefix="media-graph") as pool:
        while pending or running:
            check_cancelled()
            for index in pending.copy():
                if len(running) >= workers:
                    break
                task = tasks[index]
                if not all(p in results for p in task.parents):
                    continue
                if any(cost > slot for cost, slot in zip(task.resources, free)):
                    continue
                inputs = {name: results[name] for name in task.parents}
                check_cancelled()
                future = submit_with_context(pool, task.invoke, inputs)
                running[future] = task
                pending.remove(index)
                for axis, cost in enumerate(task.resources):
                    free[axis] -= cost
            if not running:
                raise RuntimeError("graph made no progress")
            finished, _ = wait(running, timeout=.1, return_when=FIRST_COMPLETED)
            for future in finished:
                task = running.pop(future)
                results[task.name] = future.result()
                for axis, cost in enumerate(task.resources):
                    free[axis] += cost
    check_cancelled()
    return results


def run_details(scene, people, view, notify, plan):
    """Run two independent layers and publish the scene only after both are complete."""
    tasks = [
        Task("scene", (), (6, 2048, 0), 18000, lambda _: scene(view, notify)),
        Task("people", (), (2, 1024, 0), 4000, lambda _: people(notify)),
    ]
    return execute(tasks, (plan.threads, plan.resident_mib, int(plan.gpu)),
                   workers=2, phase="scene-people")["scene"]
