"""Sample a small set of outfit references between the face and audio stages."""

from voice_studio.mod_runtime import model_resource, worker_environment

from collections import defaultdict
from contextlib import nullcontext
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter

from voice_studio.core.optional_runtime import runtime_environment
from voice_studio.core.worker_process import worker_command
from voice_studio.vision.activity_worker_session import ActivityWorkerSession
from voice_studio.vision.clothing_match import borderline_pairs, choose_sample_tracks, corroborate
from voice_studio.vision.face_appearance import describe_appearance
from voice_studio.vision.person_layers import mediapipe_interpreter

from voice_paths import dependency_path, model_path, temporary_directory

BODY_MODEL = model_path("vision", "nanodet.onnx")
MASK_MODEL = model_path("mediapipe", "selfie_multiclass_256x256.tflite")
APPEARANCE_MODEL = model_path("vision", "openvino-age-gender", "model.xml")
APPEARANCE_RUNTIME = dependency_path("face-attributes")
EXTRA_APPEARANCE_GROUPS = 4


def select_appearance_frame(track, center, picked, width, height):
    """Find a large, in-frame face near the requested part of the track."""
    radius = max(2, len(track) // 9)
    best = None
    for index in range(max(0, center - radius), min(len(track), center + radius + 1)):
        frame, (x, y, w, h) = track[index]
        if (min(w, h) < 62 or x < 0 or y < 0 or x + w > width or y + h > height
                or any(abs(frame - previous) < 3 for previous in picked)):
            continue
        rank = min(w, h), -abs(index - center), -frame
        if best is None or rank > best[0]:
            best = rank, frame
    return None if best is None else best[1]


def sample_requests(tracks, selected, width, height, appearance_faces=()):
    """Retain the outfit samples and add up to two better-sized, separated face crops."""
    requests = defaultdict(list)
    for face, index in selected.items():
        track = tracks[index - 1]
        picked = [track[len(track) // 3][0], track[len(track) * 2 // 3][0]]
        for frame in picked:
            requests[frame].append((face, index))
        if face in appearance_faces:
            for offset in (len(track) // 6, len(track) * 5 // 6):
                frame = select_appearance_frame(track, offset, picked, width, height)
                if frame is not None:
                    requests[frame].append((face, index, "appearance"))
                    picked.append(frame)
    visible = defaultdict(list)
    for track_id, track in enumerate(tracks, 1):
        for frame, (x, y, w, h) in track:
            if frame in requests:
                box = [max(0., min(1., float(value / axis))) for value, axis in
                       ((x, width), (y, height), (w, width), (h, height))]
                visible[frame].append([track_id, *box])
    return requests, visible


def save_references(source, folder, requests, visible):
    """Decode the existing video proxy once and write only requested sample frames."""
    import cv2

    capture = cv2.VideoCapture(str(source))
    saved = []
    try:
        for index in range(max(requests) + 1):
            if not capture.grab():
                break
            if index not in requests:
                continue
            ok, frame = capture.retrieve()
            filename = f"{index}.jpg"
            try:
                if ok and cv2.imwrite(str(folder / filename), frame, [cv2.IMWRITE_JPEG_QUALITY, 92]):
                    saved.append({"file": filename, "timeMs": index * 40, "targets": requests[index],
                                  "faces": visible[index]})
            except cv2.error:
                continue
    finally:
        capture.release()
    return saved


def clothing_environment(runtime):
    """Use the same native options for a resident or one-shot sampling worker."""
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "PYTHONPATH": str(APPEARANCE_RUNTIME)}
    return runtime_environment(runtime, env) if runtime else env


def clothing_worker_session():
    """Keep deterministic image-mode models resident only within one video stage."""
    interpreter, runtime = mediapipe_interpreter()
    if not interpreter or os.environ.get("VOICE_CLOTHING_PROFILE", "1") == "0":
        return nullcontext()
    command = worker_command(interpreter, "voice_studio.workers.clothing_sample_worker")
    return ActivityWorkerSession(command, (), environment=clothing_environment(runtime))


def collect_samples(source, tracks, selected, width, height, appearance_faces=(), *, worker=None):
    """Read a bounded sidecar of descriptors from the MediaPipe interpreter."""
    requests, visible = sample_requests(tracks, selected, width, height, appearance_faces)
    with temporary_directory() as raw:
        folder = Path(raw)
        frames = save_references(source, folder, requests, visible)
        request = folder / "clothing.json"
        request.write_text(json.dumps({"frames": frames, "models": {
            "body": str(BODY_MODEL), "masks": str(MASK_MODEL), "appearance": str(APPEARANCE_MODEL),
        }}), encoding="utf-8")
        if worker is not None:
            rows = worker.request([request], 22).get("samples")
            if not isinstance(rows, list):
                raise ValueError("Clothing worker returned no sample list")
            return rows
        interpreter, runtime = mediapipe_interpreter()
        if interpreter is None:
            raise ValueError("MediaPipe runtime is unavailable")
        env = worker_environment(clothing_environment(runtime))
        response = subprocess.check_output(worker_command(interpreter, "voice_studio.workers.clothing_sample_worker", request),
                                           env=env, stderr=subprocess.DEVNULL, timeout=22)
        return json.loads(response)


def review_clothing(source, tracks, signatures, aliases, width, height, active_faces=(), *, worker=None):
    """Keep baseline face groups when optional outfit evidence is missing or inconclusive."""
    report = {"status": "unavailable", "proposals": 0, "samples": 0, "matches": []}
    if os.environ.get("VOICE_CLOTHING_PROFILE", "1") == "0":
        return aliases, {}, {**report, "status": "disabled"}
    if not mediapipe_interpreter()[0]:
        return aliases, {}, report
    body_model = model_resource('vision.objects', 'builtin.nanodet', BODY_MODEL)
    mask_model = model_resource('vision.segmentation', 'builtin.mediapipe-selfie', MASK_MODEL)
    appearance_model = model_resource('vision.appearance', 'builtin.age-gender', APPEARANCE_MODEL)
    has_clothing = body_model and body_model.is_file() and mask_model and mask_model.is_file()
    has_appearance = appearance_model and appearance_model.is_file()
    if not (has_clothing or has_appearance):
        return aliases, {}, report
    active_faces = tuple(active_faces)
    pairs = borderline_pairs(tracks, signatures, aliases) if has_clothing else []
    selected = choose_sample_tracks(tracks, aliases, pairs, active_faces)
    report["proposals"] = len(pairs)
    if not selected:
        return aliases, {}, {**report, "status": "skipped"}
    started = perf_counter()
    try:
        priorities = dict.fromkeys((*active_faces, *selected))
        appearance_faces = [face for face in priorities if face in selected][:EXTRA_APPEARANCE_GROUPS]
        samples = collect_samples(source, tracks, selected, width, height,
                                  appearance_faces if has_appearance else (), worker=worker)
    except (OSError, ValueError, subprocess.SubprocessError):
        return aliases, {}, {**report, "status": "failed"}
    outfit_samples = [sample for sample in samples if "hist" in sample]
    revised, matches, descriptions = corroborate(pairs, outfit_samples, aliases)
    face_aliases = {face: revised[index] for face, index in selected.items()}
    appearance = describe_appearance(samples, face_aliases, allow_age_consensus=True)
    return revised, descriptions, {**report, "status": "ok" if samples else "unavailable",
                                   "samples": len(samples), "matches": matches,
                                   "appearance": appearance,
                                   "elapsedMs": round((perf_counter() - started) * 1000)}
