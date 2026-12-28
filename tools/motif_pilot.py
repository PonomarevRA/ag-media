"""Run an offline comparison of endpoint retrieval and exact ordered structural matching."""

from collections import Counter
import json
from statistics import mean, median
from time import perf_counter_ns

from tools.motif_pilot_cases import POSITIVES, examples


def _reject(query, candidate, exact):
    """
    Gate by scope and terminal state before comparing the full ordered path.
    """
    if query.project != candidate.project or query.route != candidate.route:
        return "scope"
    if exact and candidate.gap:
        return candidate.gap
    if not candidate.steps or candidate.steps[-1] != query.steps[-1]:
        return "terminal"
    if not exact:
        return None
    if len(query.steps) != len(candidate.steps):
        return "length"
    if len(candidate.times) != len(candidate.steps) or len(candidate.pins) != len(candidate.steps):
        return "incomplete"
    if not all(candidate.pins) or len(set(candidate.pins)) != len(candidate.pins):
        return "incomplete"
    if any(b <= a for a, b in zip(candidate.times, candidate.times[1:])):
        return "clock"
    if candidate.steps != query.steps:
        return "ordered_types"
    return None


def search(query, rows, *, exact=True, budget=64):
    """
    Search a bounded list in input order. Keep local evidence pins for interpretation.
    """
    if type(budget) is not int or budget < 1 or len(query.steps) < 2 or _reject(query, query, True):
        raise ValueError("Expected a complete query and positive budget")
    hits, rejected = [], Counter()
    seen = {query.pins}
    for row in rows[:budget]:
        reason = _reject(query, row, exact)
        if reason:
            rejected[reason] += 1
        elif row.pins in seen:
            rejected["same_occurrence"] += 1
        else:
            seen.add(row.pins)
            hits.append(dict(case=row.case, pins=row.pins, times_ms=row.times, steps=row.steps))
    return dict(hits=hits, rejected=dict(rejected), examined=min(len(rows), budget),
                stop="exhausted" if len(rows) <= budget else "budget")


def _score(query, rows, exact, repeats):
    """
    Time retrieval only and report precision at three across all cyclic tie orders.
    """
    durations = []
    for _ in range(repeats):
        start = perf_counter_ns()
        result = search(query, rows, exact=exact)
        durations.append((perf_counter_ns() - start) / 1000)
    ids = [hit["case"] for hit in result["hits"]]
    ties = []
    for index in range(len(rows)):
        shifted = search(query, rows[index:] + rows[:index], exact=exact)
        ties.append(sum(hit["case"] in POSITIVES for hit in shifted["hits"][:3]) / 3)
    return dict(result, coverage=result["examined"] / len(rows),
                recall=len(set(ids) & set(POSITIVES)) / len(POSITIVES),
                precision_at_3=len(set(ids[:3]) & set(POSITIVES)) / 3,
                rotated_precision_at_3=mean(ties), p50_us=median(durations),
                p95_us=sorted(durations)[(95*repeats - 1)//100])


def run(repeats=201):
    """
    Measure both strategies on identical, pre-labelled cases without publishing a graph.
    """
    if type(repeats) is not int or repeats <= 0:
        raise ValueError("Expected positive repeats")
    start = perf_counter_ns()
    cases = examples()
    report = dict(preparation_ms=(perf_counter_ns() - start)/1e6, repeats=repeats, positives=POSITIVES)
    for name, (query, *rows) in cases.items():
        report[name] = {"endpoint": _score(query, rows, False, repeats),
                        "ordered": _score(query, rows, True, repeats)}
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
