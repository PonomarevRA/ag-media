"""Light-ASD microbenchmark on deterministic synthetic inputs and real installed weights."""
from pathlib import Path
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
import sys
import time
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voice_studio.core.optional_runtime import runtime_path
sys.path[1:1] = [str(runtime_path(name)) for name in ("light-asd", "vision")]
import numpy as np
import torch
from voice_paths import model_path
from voice_studio.workers import light_asd_worker as worker
from voice_studio.workers import asd_compute as compute


def options():
    """Always include both CPU paths and benchmark available accelerators."""
    yield "cpu", "fp32"
    yield "cpu-shared", "fp32"
    if compute.policy.enabled() and not compute.MANAGER.plan().gpu:
        return
    for backend in compute.devices(verify=True):
        for suffix in ("-hybrid", ""):
            for precision in ("fp32", "fp16"):
                yield backend + suffix, precision


def probe(count):
    """Use deterministic synthetic face crops and MFCC-like inputs."""
    rng = np.random.default_rng(count)
    video = rng.integers(0, 256, (count, 112, 112), dtype=np.uint8)
    audio = rng.normal(0, 10, (4 * count, 13))
    return video, audio


def check(reference, scores):
    """Check all scores and downstream speaker, thumbnail and mean decisions."""
    delta = float(np.max(np.abs(reference - scores)))
    return dict(max_abs=delta, ok=bool(
        delta <= 1e-4 and np.array_equal(reference >= 0, scores >= 0)
        and np.argmax(reference) == np.argmax(scores)
        and round(float(reference.mean()), 3) == round(float(scores.mean()), 3)))


@torch.inference_mode()
def measure(modules, choice, precision, inputs, refs, repeats, audio_worker):
    """Time the entire score including transfers and amortize the cold first call."""
    network, classifier = modules
    start = time.perf_counter()
    scorer = None
    if choice != "cpu":
        device = "cpu" if choice == "cpu-shared" else choice.removesuffix("-hybrid")
        scorer = compute.DeviceScorer(network, classifier, device, precision, choice.endswith("-hybrid"))
    scratch = worker.AudioVisualScratch()
    setup = time.perf_counter() - start
    checks = []
    cost = setup
    for video, audio in inputs:
        timings = []
        count = len(video)
        valid = True
        maximum = 0.0
        for _ in range(repeats + 1):
            start = time.perf_counter()
            if scorer:
                scores = scorer.score(video, audio)
            else:
                scores = worker.audio_visual_scores(network, classifier, video, audio,
                                                    scratch=scratch, audio_worker=audio_worker)
            timings.append(time.perf_counter() - start)
            comparison = check(refs.setdefault(count, scores), scores)
            valid &= comparison["ok"]
            maximum = max(maximum, comparison["max_abs"])
        warm = median(timings[1:])
        cost += timings[0] + repeats * warm
        checks.append(dict(frames=count, seconds=timings, warm_s=warm, max_abs=maximum, ok=valid))
    return dict(device=choice, precision=precision, checks=checks, setup_s=setup, cost_s=cost)


def main():
    """Write calibration only on request, allowing FP32 improvements of at least 10%."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--repeats", type=int, default=3, choices=range(1, 21))
    args = parser.parse_args()
    compute.policy.configure_studio()
    model = model_path("vision", "light-asd", "pretrain_AVA_CVPR.model")
    modules = worker.load_model(model)
    inputs = [probe(n) for n in (54, 177)]
    refs = {}
    rows = []
    cores = worker.stage_threads(worker.host_threads())
    overlap = cores >= 14 and 2 * torch.get_num_threads() + 2 <= cores
    scope = ThreadPoolExecutor(max_workers=1) if overlap else nullcontext()
    with scope as audio_worker:
        for device, precision in options():
            try:
                row = measure(modules, device, precision, inputs, refs, args.repeats, audio_worker)
            except compute.FAILURES as exc:
                if device == "cpu":
                    raise
                row = dict(device=device, precision=precision, error=type(exc).__name__)
            print(json.dumps(row), flush=True)
            rows.append(row)
    baseline = rows[0]
    eligible = [r for r in rows if r.get("checks") and r["precision"] == "fp32"
                and all(x["ok"] for x in r["checks"])
                and r["cost_s"] <= 0.90 * baseline["cost_s"]]
    selected = min(eligible, key=lambda x: x["cost_s"], default=baseline)
    profile = dict(device=selected["device"], approved=bool(eligible),
                   signature=compute.signature(model))
    print("Selected", profile["device"])
    report = dict(synthetic=True, threads=torch.get_num_threads(), overlap=overlap,
                  profile=profile, rows=rows)
    reports = compute.policy.home()
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "asd-compute.json").write_text(json.dumps(report, indent=2) + "\n")
    if args.apply:
        home = compute.policy.home()
        home.mkdir(parents=True, exist_ok=True)
        (home / "asd-profile.json").write_text(json.dumps(profile, indent=2) + "\n")


if __name__ == "__main__":
    main()
