"""Prepare only the independent NanoDet forwards of ready face windows."""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep

from voice_studio.core.analysis_cancel import check_cancelled, kill_worker
from voice_studio.core.worker_process import worker_command
from voice_studio.inference_pilot import event
from voice_studio.mod_runtime import is_replacement
from voice_studio.vision.geometry_reuse import identity

MODULE = "voice_studio.vision.scene.window_inference"
MAX_ROWS = 1024
MAX_SECONDS = 35


def _eligible():
    """
    Keep replacement, temporal and tensor providers on the ordinary path.
    """
    return (not os.getenv("AG_MEDIA_TEMPORAL")
            and os.getenv("AG_MEDIA_NANODET_BATCH", "1") == "1"
            and not is_replacement("vision.objects", "builtin.nanodet"))


def _route(detector):
    """
    Identify the scalar CPU model and runtime, declining graph and portable sessions.
    """
    import cv2

    if detector.graph is not None or getattr(detector.portable, "provider", None):
        return None
    stamp = identity(Path(detector.weights))
    if stamp is None:
        return None
    return [cv2.__version__, list(stamp), list(detector.outputs)]


def _monitor(child, root, state):
    """
    Publish ready window indices to one child, then stop it at the next sample.

    Check both upload cancellation and local retirement. A stalled child gets a
    short grace period to flush completed proposals before forced cleanup.
    """
    workers = state["workers"]
    pending = dict(enumerate(state["plan"]))
    deadline = monotonic() + MAX_SECONDS
    while child.poll() is None and monotonic() < deadline:
        check_cancelled()
        if state["cancel"].is_set():
            return False
        for index, (_, _, offset, _) in list(pending.items()):
            if workers[index % len(workers)].scene_masks.get(offset):
                (root / str(index)).touch()
                del pending[index]
        if not pending or (state.get("tasks") and all(t.done() for t in state["tasks"])):
            (root / "stop").touch()
            break
        state["cancel"].wait(.04)
    return child.wait(timeout=.4) == 0


def prepare_windows(samples, state, sampling):
    """
    Stage primary detections in the JPEG batch's private scratch, returning its path.

    The parent stays free of native vision dependencies. Failures leave the normal
    scene worker in charge. Upload cancellation propagates after the child exits.
    """
    from voice_studio.vision.video_revolver import PYTHON, VISION, vision_environment
    from voice_studio.vision.video_scene import scene_pilot_features

    check_cancelled()
    if samples is None or state["cancel"].is_set() or not _eligible():
        return None
    root = samples.folder.resolve() / "early-objects"
    try:
        root.mkdir()
        plan = {"inputs": samples.inputs, "source": samples.source_id, "sampling": sampling,
                "track": bool(scene_pilot_features().get("objectTrackContinuation")),
                "windows": [window[:2] for window in state["plan"]], "rows": samples.plan[:MAX_ROWS]}
        (root / "plan").write_text(json.dumps(plan))
        env = vision_environment(MODULE, [VISION])
        with subprocess.Popen(worker_command(PYTHON, MODULE, root), env=env, stdin=subprocess.DEVNULL,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as child:
            try:
                success = _monitor(child, root, state)
            finally:
                kill_worker(child, isolated=False)
        check_cancelled()
        if success and not state["cancel"].is_set() and (root / "results").is_file():
            return str(root)
        event("scene_window_skip", code=child.returncode)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        event("scene_window_skip", reason=type(exc).__name__)
    return None


def _ready_rows(root, plan):
    """
    Yield each selected row once from the core interval of a published window.
    """
    pending = dict(enumerate(plan["windows"]))
    stop = root / "stop"
    deadline = monotonic() + MAX_SECONDS
    while pending and monotonic() < deadline and not stop.exists():
        for index, (start, end) in list(pending.items()):
            if not (root / str(index)).exists():
                continue
            del pending[index]
            event("scene_window_started", window=index, windows=len(plan["windows"]))
            for position, row in enumerate(plan["rows"]):
                if stop.exists() or monotonic() >= deadline:
                    return
                if (start <= row["timeMs"] < end and row["objects"]
                        and not row.get("supplementalOnly")):
                    yield position, row
        if pending:
            sleep(.02)


def _key(row):
    """
    Match native ordinals and source timestamps even after a delta decode reindexes JPEGs.
    """
    return f'{row["sourceFrame"]}/{row["timeMs"]}'


def _pixels(image):
    """
    Bind proposals to the complete decoded BGR raster, including its dimensions.
    """
    return [list(image.shape), image.dtype.str, sha256(image).hexdigest()]


def _run(root):
    """
    Run one private scalar detector, retaining proposals without decoded frames.

    The final worker owns calibration, adaptive retries, all tracking and shot state.
    """
    import cv2
    from voice_paths import model_path
    from voice_studio.vision.scene_objects import ObjectDetector, TRACKING_PROPOSAL_SCORE, PROPOSAL_SCORE

    cv2.setNumThreads(0)
    plan = json.loads((root / "plan").read_text())
    detector = ObjectDetector(model_path("vision", "nanodet.onnx"))
    route = _route(detector)
    if route is None:
        return
    rows = {}
    started = monotonic()
    from voice_studio.vision.scene.frame_pages import open_pages
    pages = open_pages(root.parent)
    for index, row in _ready_rows(root, plan):
        path = root.parent / f"{index:04}.jpg"
        image = pages.decode(path, cv2) if pages else cv2.imread(str(path))
        if image is None:
            continue
        sectors = bool(row["sectors"])
        anchor = sectors and plan["sampling"] == "small-detail"
        threshold = TRACKING_PROPOSAL_SCORE if plan["track"] and not anchor else PROPOSAL_SCORE
        views = detector.prepare_views(image, sectors, threshold)
        rows[_key(row)] = [_pixels(image), sectors, threshold, [items for _, _, items in views]]
    if rows and route == _route(detector):
        data = {key: plan[key] for key in ("inputs", "source", "sampling", "track")}
        data.update(route=route, rows=rows)
        raw = json.dumps(data, allow_nan=False).encode()
        (root / "results").write_bytes(sha256(raw).digest() + raw)
    event("scene_window_inference", samples=len(rows), views=detector.model_runs,
          elapsed_ms=round((monotonic() - started) * 1000))


def read_results(request, detector, track):
    """
    Admit only complete proposals from the same source, decode settings and model.
    """
    try:
        if not _eligible():
            return {}
        raw = (Path(request["earlyObjects"]) / "results").read_bytes()
        if sha256(raw[32:]).digest() != raw[:32]:
            return {}
        data = json.loads(raw[32:])
        inputs = request["scrollInputs"]
        stamp = identity(Path(inputs[-1]))
        route = _route(detector)
        if (stamp and data["inputs"] == inputs and data["source"] == list(stamp)
                and data["sampling"] == request["objectSampling"] and data["track"] == track
                and route and data["route"] == route):
            return data["rows"]
    except (KeyError, IndexError, OSError, TypeError, ValueError):
        pass
    return {}


def restore_views(rows, sample, image, sectors, threshold):
    """
    Rebuild frame-local prepared views only on exact pixel and routing matches.

    Copy proposals because foreground projection can modify their boxes.
    """
    from copy import deepcopy
    from voice_studio.vision.scene_objects import primary_views

    entry = rows.get(_key(sample))
    if not entry:
        return None
    pixels, tiled, score, proposals = entry
    if tiled != sectors or score != threshold or pixels != _pixels(image):
        return None
    views = list(primary_views(image, sectors))
    if len(views) != len(proposals):
        return None
    return [(view, score, deepcopy(objects)) for view, objects in zip(views, proposals)]


if __name__ == "__main__":
    _run(Path(sys.argv[1]))
