"""Overlap native screen decoding and depth with independent, ordered scene work."""
from copy import deepcopy

from voice_studio.mod_runtime import submit_with_context
from voice_studio.inference_pilot import event


def predecode(worker, screen, decode):
    """Start only native PNG decoding. Recognition still obeys its original crop order."""
    from voice_studio.vision.scene.screens import decode_detail

    plan = screen.screens.detail_states.plan()
    if plan and screen.request.get("scrollInputs"):
        screen.screens.pending_detail = submit_with_context(
            worker, decode_detail, screen.folder, screen.request, plan, decode)


def start_dense(worker, edge_pool, primary, screen, objects, sample):
    """Overlap dense panel extraction with object checks once the OCR inputs are final."""
    import os
    if (os.getenv("AG_DAG_DENSE_AHEAD") != "1" or os.getenv("AG_MEDIA_PILOT") != "1"
            or worker is None or primary is None or not primary.done() or edge_pool is None
            or objects.display_candidates or not screen.request.get("scrollClock")):
        return
    from voice_studio.vision.scene.panel_workers import panel_workers

    # UI observation has joined. No display retry can change primary readings.
    # Only the owner touches the panel indexes. The worker takes a private snapshot.
    screen.screens.retain_recognized_screens(primary.result()[0])
    candidates = deepcopy(screen.screens.scroll_candidates)
    with panel_workers(edge_pool):
        screen.pending_dense = submit_with_context(worker, sample, screen.folder, screen.request, candidates)
    event("dense_ahead", candidates=len(candidates))


def projection(frames):
    """Freeze only the object coordinates, ordering and labels consumed by the depth model."""
    return [{"sourceFrame": row["sourceFrame"], "objects": [
        {"label": obj["label"], "box": deepcopy(obj["box"])} for obj in row["objects"]]}
            for row in frames if row.get("objects")]


def start_depth(worker, frames, samples, folder, cv2):
    """Use a private copy so text and supplemental UI rows cannot race with depth results."""
    from voice_studio.vision.depth_scene import annotate_depth

    projected = projection(frames)
    # Faces alone may also be depth candidates. Preserve every empty object row.
    private = [{"sourceFrame": row["sourceFrame"], "objects": []} for row in frames]
    by_frame = {frame["sourceFrame"]: frame for frame in private}
    for row in projected:
        by_frame[row["sourceFrame"]]["objects"] = row["objects"]
    future = submit_with_context(worker, annotate_depth, private, samples, folder, cv2)
    return future, private, projected


def apply_depth(pending, frames, samples, folder, cv2):
    """Recheck source ordinals before applying measured pairs to the final observations."""
    from voice_studio.vision.depth_scene import annotate_depth

    future, private, inputs = pending
    report = future.result()
    final = {frame["sourceFrame"]: frame for frame in frames}
    if (len(final) != len(frames) or inputs != projection(frames)
            or [row["sourceFrame"] for row in private] != list(final)
            or len({row["sourceFrame"] for row in private}) != len(private)
            or any(row["sourceFrame"] not in final for row in private)):
        return annotate_depth(frames, samples, folder, cv2)
    for row in private:
        target = final[row["sourceFrame"]]
        for field in ("depthMeasured", "depthPairs"):
            if field in row:
                target[field] = row[field]
    event("stream_depth", frames=len(private))
    return report
