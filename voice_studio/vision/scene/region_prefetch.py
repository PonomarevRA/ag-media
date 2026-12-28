"""Hide independent scalar NanoDet crop forwards behind UI layout work."""
from contextlib import contextmanager
from hashlib import sha256
import os
from threading import Event

from voice_studio.vision.frame_pool import read_frame
from voice_studio.inference_pilot import event
from voice_studio.mod_runtime import submit_with_context
from voice_studio.vision.scene.window_inference import _eligible, _route

MAX_FORWARDS = 192


def crop_key(view):
    """Identify the exact unpadded input of the scalar built-in detector."""
    return view.shape, view.dtype.str, sha256(view.tobytes()).digest()


def prepare(detector, route, folder, samples, stop):
    """Use a private OpenCV network. Never modify the foreground detector or its retry budget."""
    import cv2
    from voice_studio.vision.frame_change_objects import crop_bounds
    from voice_studio.vision.scene_objects import resize_view

    worker = detector.fork()
    if _route(worker) != route:
        return {}
    predictions = {}
    assisted = any('changeBands' in row for row in samples)
    for index, row in enumerate(samples):
        if stop.is_set() or len(predictions) >= MAX_FORWARDS:
            break
        regions = row.get("changeRegions")
        if not regions:
            continue
        if assisted:
            # The foreground takes only the first compact region outside a panel.
            # If it later chooses a different region, the normal detector handles it.
            regions = [r for r in regions if r["box"][2] * r["box"][3] <= .06][:1]
            if not regions:
                continue
        image = read_frame(folder / f"{index:04}.jpg", cv2)
        if image is None:
            continue
        for region in regions:
            if stop.is_set() or len(predictions) >= MAX_FORWARDS:
                break
            left, top, right, bottom = crop_bounds(region["box"], image.shape[1], image.shape[0])
            view = resize_view(image[top:bottom, left:right])
            key = crop_key(view)
            if key not in predictions:
                predictions[key] = worker.detect_resized_view(view, False)
    return predictions if _route(worker) == route else {}


@contextmanager
def region_prefetch(ui, detector, folder, samples):
    """Start disposable work only when the pilot has a spare high-memory CPU lane."""
    pool = getattr(ui, "outlines", None)
    if (os.getenv("AG_DAG_REGIONS") != "1" or pool is None or detector is None
            or detector.compute is not None or not _eligible()
            or not any(row.get("changeRegions") for row in samples)):
        yield None
        return
    route = _route(detector)
    if not route:
        yield None
        return
    stop = Event()
    future = submit_with_context(pool, prepare, detector, route, folder, samples, stop)
    try:
        yield future
    finally:
        stop.set()


@contextmanager
def consume(detector, future):
    """Discard missing or failed proposals. Leave panel checks and adaptive retries in order."""
    if future is None:
        yield
        return
    try:
        proposals = future.result()
    except Exception as error:
        # This optional lane owns no output. The ordinary detector still sees every input.
        event("scene_regions_skip", reason=type(error).__name__)
        proposals = {}
    count = len(proposals)
    detector.region_proposals = proposals
    try:
        yield
    finally:
        detector.region_proposals = None
        event("scene_regions", forwards=count, consumed=count - len(proposals))
