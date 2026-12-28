"""Deterministic resource-constrained DAG planner shared by Studio and ag-container."""
import json
import sys

MAX_NODES = 128
MAX_LINE = 65536


def natural(value, maximum=10**9):
    """Reject implicit bools, negative costs and unbounded job estimates."""
    if type(value) is not int or not 0 <= value <= maximum:
        raise ValueError("invalid quantity")
    return value


def validate(graph):
    """Validate a topologically numbered graph without any file or model identifiers."""
    capacity, nodes = graph
    # v1 carries CPU, shared MiB and GPU. v2 adds an independent NPU lane.
    if len(capacity) not in (3, 4) or not 1 <= len(nodes) <= MAX_NODES:
        raise ValueError("invalid dimensions")
    for value in capacity:
        natural(value)
    for index, (needs, costs, duration) in enumerate(nodes):
        if len(needs) > index or len(set(needs)) != len(needs):
            raise ValueError("duplicate dependency")
        for parent in needs:
            natural(parent, index - 1)
        if len(costs) != len(capacity) or not natural(duration):
            raise ValueError("invalid task")
        for value, limit in zip(costs, capacity):
            natural(value, limit)


def schedule(graph):
    """Prefer the longest remaining dependency chain within each resource limit."""
    validate(graph)
    capacity, nodes = graph
    rank = [0] * len(nodes)
    for index in reversed(range(len(nodes))):
        parents, _, duration = nodes[index]
        rank[index] += duration
        for parent in parents:
            rank[parent] = max(rank[parent], rank[index])
    pending = sorted(range(len(nodes)), key=lambda i: -rank[i])
    free = list(capacity)
    done = set()
    running = {}
    starts = [None] * len(nodes)
    now = 0
    while pending or running:
        waiting = []
        for index in pending:
            parents, costs, duration = nodes[index]
            if not done.issuperset(parents) or any(cost > slot for cost, slot in zip(costs, free)):
                waiting.append(index)
                continue
            starts[index] = now
            running[index] = now + duration
            for axis, cost in enumerate(costs):
                free[axis] -= cost
        pending = waiting
        now = min(running.values())
        for index, finish in list(running.items()):
            if finish == now:
                del running[index]
                done.add(index)
                for axis, cost in enumerate(nodes[index][1]):
                    free[axis] += cost
    return starts


def serve(source, output):
    """Handle independent bounded JSON lines. A broken stream terminates the session."""
    while line := source.readline(MAX_LINE + 1):
        if len(line) > MAX_LINE or not line.endswith(b"\n"):
            return
        try:
            result = schedule(json.loads(line))
        except (TypeError, ValueError, IndexError, KeyError, RecursionError):
            result = None
        print(json.dumps(result, separators=(",", ":")), file=output, flush=True)


if __name__ == "__main__":
    serve(sys.stdin.buffer, sys.stdout)
