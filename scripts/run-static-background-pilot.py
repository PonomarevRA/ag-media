#!/usr/bin/env python3
"""Compare camera motion before and after checking static support across three frames."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from voice_studio.vision.camera_motion import (
    ENHANCED_ROLL_LIMIT_DEG, fit_background_matches, match_background, prepare_frame,
)


def appearance(frame, shape):
    """Measure mean Lab color and the dominant texture axis near each flow point."""
    height, width = shape
    reduced = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(reduced, cv2.COLOR_BGR2LAB).astype(np.float32)
    gray = cv2.cvtColor(reduced, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, scale=1 / 8)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, scale=1 / 8)
    xx = cv2.blur(gx * gx, (9, 9))
    yy = cv2.blur(gy * gy, (9, 9))
    xy = cv2.blur(gx * gy, (9, 9))
    energy = xx + yy
    axis = np.stack((xx - yy, 2 * xy), axis=-1)
    axis /= np.maximum(energy, 1e-6)[..., None]
    return cv2.blur(lab, (9, 9)), axis, np.sqrt(energy)


def normalize_pair(first, second):
    """Match the luminance range without changing feature locations or foreground masks."""
    gray, allowed = first
    target, target_allowed = second
    start = np.percentile(gray[allowed != 0], (15, 50, 85))
    end = np.percentile(target[target_allowed != 0], (15, 50, 85))
    gain = np.clip((start[2] - start[0]) / max(end[2] - end[0], 1), .6, 1.8)
    offset = float(start[1] - gain * end[1])
    transfer = np.clip(np.arange(256) * gain + offset, 0, 255).astype(np.uint8)
    return first, (cv2.LUT(target, transfer), target_allowed)


def sample(array, points):
    """Read local appearance at rounded, in-frame optical-flow coordinates."""
    x, y = np.rint(points).astype(int).T
    return array[np.clip(y, 0, array.shape[0] - 1), np.clip(x, 0, array.shape[1] - 1)]


def common_cast(start, end):
    """Ignore chroma only when a large color shift is aligned across the frame."""
    delta = (end[::8, ::8, 1:] - start[::8, ::8, 1:]).reshape(-1, 2)
    shift = np.median(delta, axis=0)
    magnitude = np.linalg.norm(shift)
    return magnitude >= 13 and np.mean(delta @ (shift / magnitude) >= 7) >= .70


def stable_points(matches, fit, first, second):
    """Keep reciprocal matches that keep local appearance and agree with the camera fit."""
    origin, destination, _ = matches
    affine = fit[1]
    geometry = np.linalg.norm(destination - (origin @ affine[:, :2].T + affine[:, 2]), axis=1) <= 1.8
    first_lab, first_axis, first_strength = first
    second_lab, second_axis, second_strength = second
    a, b = sample(first_axis, origin), sample(second_axis, destination)
    first_coherence = np.linalg.norm(a, axis=1)
    second_coherence = np.linalg.norm(b, axis=1)
    coherence = first_coherence * second_coherence
    agreement = np.einsum("ij,ij->i", a, b) >= .45 * coherence
    directional = coherence >= .14
    if common_cast(first_lab, second_lab):
        # A well-defined corner can have two nearly equal axes. Check its texture energy instead.
        start_strength = sample(first_strength, origin)
        end_strength = sample(second_strength, destination)
        weakest = np.minimum(start_strength, end_strength)
        strongest = np.maximum(start_strength, end_strength)
        corner = (np.maximum(first_coherence, second_coherence) <= .48) & (weakest >= 3)
        corner &= weakest >= .42 * strongest
        return geometry & ((directional & agreement) | corner)
    chroma = sample(first_lab, origin)[:, 1:] - sample(second_lab, destination)[:, 1:]
    return geometry & (np.linalg.norm(chroma, axis=1) <= 13) & (~directional | agreement)


def fit_matches(matches, shape):
    """Use the same fit and confidence rules for all three experimental variants."""
    if matches is not None:
        return fit_background_matches(matches, shape, ENHANCED_ROLL_LIMIT_DEG, check_local_motion=True)
    return None


def fit_normalized(first, second):
    """Retry flow after exposure correction when the raw fit has insufficient support."""
    corrected = match_background(*normalize_pair(first, second))
    return corrected, fit_matches(corrected, first[0].shape)


def report_fit(fit, references, objects, shape):
    """Report transform error on annotated background points and residual object motion."""
    if fit is None:
        return {"status": "insufficient"}
    motion, affine, _, support = fit
    height, width = shape
    scale = np.asarray([width, height])
    result = {"status": "ok", "support": support, "confidence": motion["confidence"],
              "affine": affine.round(6).tolist()}
    for label, tracks in (("background", references), ("objects", objects)):
        if not tracks:
            continue
        pairs = np.asarray(tracks, dtype=np.float32).reshape(-1, 2, 2)
        start, end = pairs[:, 0] * scale, pairs[:, 1] * scale
        expected = start @ affine[:, :2].T + affine[:, 2]
        residual = np.linalg.norm(end - expected, axis=1)
        result[label + "RawPx"] = np.linalg.norm(end - start, axis=1).round(3).tolist()
        result[label + "ResidualPx"] = residual.round(3).tolist()
    return result


def pilot(frames, masks, references=(), objects=()):
    """Compare raw flow, exposure correction and a three-frame appearance check."""
    prepared = [prepare_frame(frame, (), mask) for frame, mask in zip(frames, masks)]
    if any(view is None or not np.any(view[1]) for view in prepared):
        return {"status": "insufficient"}
    shape = prepared[0][0].shape
    if any(view[0].shape != shape for view in prepared):
        return {"status": "insufficient"}
    started = perf_counter_ns()
    final_raw = match_background(prepared[0], prepared[2])
    base = fit_matches(final_raw, shape)
    baseline_ms = (perf_counter_ns() - started) / 1e6
    started = perf_counter_ns()
    middle_matches = match_background(prepared[0], prepared[1])
    middle_fit = fit_matches(middle_matches, shape)
    if middle_fit is None:
        middle_matches, middle_fit = fit_normalized(prepared[0], prepared[1])
    final_matches, final_fit = (fit_normalized(prepared[0], prepared[2])
                               if base is None else (final_raw, base))
    normalized_ms = (perf_counter_ns() - started) / 1e6
    verified = None
    retained = []
    started = perf_counter_ns()
    if middle_fit is not None and final_fit is not None:
        views = [appearance(frame, shape) for frame in frames]
        first_good = stable_points(middle_matches, middle_fit, views[0], views[1])
        known = {tuple(point) for point in middle_matches[0][first_good]}
        last_good = stable_points(final_matches, final_fit, views[0], views[2])
        stable = np.asarray([ok and tuple(point) in known for point, ok in zip(final_matches[0], last_good)])
        origin, target, candidates = final_matches
        retained = origin[stable].round(2).tolist()
        verified = fit_matches((origin[stable], target[stable], candidates), shape)
    verified_ms = (perf_counter_ns() - started) / 1e6
    return {"raster": [shape[1], shape[0]], "retained": retained,
            "raw": report_fit(base, references, objects, shape),
            "normalized": report_fit(final_fit, references, objects, shape),
            "static": report_fit(verified, references, objects, shape),
            "timingMs": [round(value, 3) for value in (baseline_ms, normalized_ms, verified_ms)]}


def read_frames(path, stamps):
    """Seek source milliseconds without running any detection models."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(path)
    frames = []
    try:
        for stamp in stamps:
            cap.set(cv2.CAP_PROP_POS_MSEC, stamp)
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Could not decode {path} at {stamp} ms")
            frames.append(frame)
    finally:
        cap.release()
    return frames


def mask_boxes(frame, boxes):
    """Exclude optional vehicle or person boxes in source-normalized coordinates."""
    if not boxes:
        return None
    height, width = frame.shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    for x, y, w, h in boxes:
        left, top = max(0, int(x * width)), max(0, int(y * height))
        right, bottom = min(width, int(np.ceil((x + w) * width))), min(height, int(np.ceil((y + h) * height)))
        mask[top:bottom, left:right] = 255
    return mask


def evaluate_cases(cases, directory):
    """Run preselected triplets whose bounds are inside one continuous shot."""
    outcomes = {}
    for case in cases:
        stamps = case["timeMs"]
        if len(stamps) != 3 or not stamps[0] < stamps[1] < stamps[2]:
            raise ValueError("Each case requires three ascending source timestamps")
        video = directory / Path(case["source"]).expanduser()
        frames = read_frames(video, stamps)
        boxes = case.get("boxes", [[], [], []])
        masks = [mask_boxes(frame, found) for frame, found in zip(frames, boxes, strict=True)]
        outcomes[case["name"]] = pilot(frames, masks, case.get("background", ()), case.get("objects", ()))
    return outcomes


def main():
    """Read a local JSON manifest and write machine-readable measurements to stdout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--source-dir", type=Path, help="Directory for video paths relative to the manifest")
    args = parser.parse_args()
    input_path = args.manifest.resolve()
    cv2.setNumThreads(1)
    print(json.dumps(evaluate_cases(json.loads(input_path.read_text()), args.source_dir or input_path.parent),
                     indent=2))


if __name__ == "__main__":
    main()
