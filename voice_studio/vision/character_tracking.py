"""Track a user-selected visual character within one contiguous image sequence."""

import cv2
import numpy as np

from voice_studio.vision.track_clarity_plan import normalized_box, overlap
from voice_studio.vision.track_clarity_worker import (
    inner_patch, patch_signature, pixel_box, point_affine, roi_points, same_scene,
)

MAX_REACQUISITION_MS = 160


def palette(image, bounds):
    """Measure color in the center of a box, away from the surrounding scene."""
    patch = inner_patch(image, bounds)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    histogram = cv2.calcHist([hsv], [0, 1], None, [12, 4], [0, 180, 0, 256])
    return cv2.normalize(histogram, None, alpha=1, norm_type=cv2.NORM_L1)


def flow_bounds(previous, current, bounds):
    """Project the last box from reciprocal feature matches within its edges."""
    points = roi_points(previous, bounds)
    transform = point_affine(previous, current, bounds, points)
    if transform is None:
        return None
    affine, scale, _ = transform
    center = bounds[:2] + bounds[2:] / 2
    projected = affine[:, :2] @ center + affine[:, 2]
    size = bounds[2:] * scale
    return np.r_[projected - size / 2, size]


def search_region(image, bounds, projected):
    """Limit template search to the previous box and its short-term motion."""
    height, width = image.shape[:2]
    w, h = bounds[2:]
    margin_x, margin_y = max(12, w * .65), max(12, h * .65)
    start = np.minimum(bounds[:2], projected[:2])
    end = np.maximum(bounds[:2] + bounds[2:], projected[:2] + projected[2:])
    left, top = max(0, int(start[0] - margin_x)), max(0, int(start[1] - margin_y))
    right, bottom = min(width, int(end[0] + margin_x)), min(height, int(end[1] + margin_y))
    return image[top:bottom, left:right], (left, top)


def template_candidates(search, origin, template, size):
    """Yield the strongest matches at one scale, skipping near-duplicate peaks."""
    w, h = size
    patch_width, patch_height = round(w * .86), round(h * .86)
    if not (7 <= patch_width <= search.shape[1] and 7 <= patch_height <= search.shape[0]):
        return
    resized = cv2.resize(template, (patch_width, patch_height), interpolation=cv2.INTER_LINEAR)
    response = cv2.matchTemplate(search, resized, cv2.TM_CCOEFF_NORMED)
    for _ in range(2):
        _, similarity, _, (x, y) = cv2.minMaxLoc(response)
        if similarity < .50:
            break
        left = origin[0] + x - (w - patch_width) / 2
        top = origin[1] + y - (h - patch_height) / 2
        yield np.array([left, top, w, h]), similarity
        radius_x, radius_y = max(1, round(w * .43)), max(1, round(h * .43))
        response[max(0, y - radius_y):y + radius_y + 1, max(0, x - radius_x):x + radius_x + 1] = -1


def motion_candidates(previous, current, bounds, reference):
    """Use both local optical flow and bounded searches at nearby sizes."""
    projected = flow_bounds(previous, current, bounds)
    if projected is not None:
        shape = patch_signature(current, projected)
        if shape is not None:
            yield projected, float(np.vdot(shape, reference))
    else:
        projected = bounds
    search, origin = search_region(current, bounds, projected)
    template = inner_patch(previous, bounds)
    for scale in (1, .89, 1.12):
        yield from template_candidates(search, origin, template, projected[2:] * scale)


def chroma(image):
    """Emphasize large color regions when an animated character changes pose."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = 0
    return cv2.GaussianBlur(lab, (11, 11), 0)


def color_candidates(previous, image, bounds):
    """Retry local matching with color structure when contours change abruptly."""
    search, origin = search_region(chroma(image), bounds, bounds)
    template = inner_patch(chroma(previous), bounds)
    deviation = cv2.meanStdDev(template)[1]
    if max(deviation.ravel()) < 2:
        return
    for scale in (1, .89, 1.12):
        yield from template_candidates(search, origin, template, bounds[2:] * scale)


def clip_candidate(candidate, dimensions):
    """Allow minor edge clipping while rejecting boxes with poor visibility."""
    if not np.isfinite(candidate).all():
        return None
    left, top = np.maximum(candidate[:2], 0)
    right, bottom = np.minimum(candidate[:2] + candidate[2:], dimensions[:2])
    clipped = np.array([left, top, right - left, bottom - top])
    if min(clipped[2:]) < 8 or np.min(clipped[2:] / candidate[2:]) < .84:
        return None
    return clipped


def confirmed_candidates(image, gray, proposals, anchor, colors, *, color_only=False, recovering=False):
    """Rank candidates with an immutable palette and appearance check."""
    height, width = gray.shape
    dimensions = np.array([width, height, width, height])
    candidates = []
    for candidate, similarity in proposals:
        if similarity < .50 or (clipped := clip_candidate(candidate, dimensions)) is None:
            continue
        box = (clipped / dimensions).tolist()
        signature = patch_signature(gray, clipped)
        if signature is None:
            continue
        color = 1 - cv2.compareHist(colors, palette(image, clipped), cv2.HISTCMP_BHATTACHARYYA)
        if color_only:
            # A color-only match needs stronger evidence from the original box.
            if color < .75:
                continue
            score = .60 * similarity + .40 * color
            if score < .70:
                continue
        else:
            shape = float(np.vdot(anchor, signature))
            if color < .50 or (shape < .20 and color < .77):
                continue
            score = .64 * similarity + .23 * color + .13 * max(0, shape)
            if score < .59:
                continue
            if recovering and (shape < .42 or color < .72 or score < .69):
                continue
        candidates.append((score, box, clipped, signature))
    candidates.sort(key=lambda row: row[0], reverse=True)
    return candidates


def match_character(image, gray, previous_image, previous_gray, bounds, recent, anchor, colors, *, recovering=False):
    """Check shape and motion first, falling back to a distinctive color layout."""
    proposals = motion_candidates(previous_gray, gray, bounds, recent)
    candidates = confirmed_candidates(image, gray, proposals, anchor, colors, recovering=recovering)
    if not candidates and not recovering:
        proposals = color_candidates(previous_image, image, bounds)
        candidates = confirmed_candidates(image, gray, proposals, anchor, colors, color_only=True)
    if not candidates:
        return None
    score, box, clipped, signature = candidates[0]
    if any(score - other < .06 and overlap(box, second) < .36 for other, second, *_ in candidates[1:]):
        return None
    return clipped, signature, box, score


def color_cut(previous, current):
    """Catch large chromatic jumps between shots of similar luminance."""
    delta = cv2.absdiff(previous, current).max(axis=2)
    return float((delta >= 58).mean()) >= .68


def track_character_frames(frames, anchor_box, *, observe=None):
    """Track timed BGR frames and optionally report each accepted box with its pixels."""
    box = normalized_box(anchor_box)
    if box is None:
        raise ValueError("The character anchor must be a normalized [x,y,width,height] box.")
    sequence = iter(frames)
    first = next(sequence, None)
    if first is None:
        raise ValueError("No frame is available at the character anchor.")
    time_ms, image = first
    previous = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    bounds = pixel_box(box, previous.shape)
    anchor = patch_signature(previous, bounds)
    samples = [{"timeMs": time_ms, "box": box, "basis": "anchor"}]
    if observe is not None:
        observe(time_ms, image, box)
    if anchor is None:
        return {"samples": samples, "status": "no-texture", "stopMs": time_ms}

    colors = palette(image, bounds)
    recent = anchor
    previous_image = image
    previous_preview = cv2.resize(image, (48, 28), interpolation=cv2.INTER_AREA)
    scene_previous = previous
    lost_at = None
    gaps = []
    for stamp, image in sequence:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        preview = cv2.resize(image, (48, 28), interpolation=cv2.INTER_AREA)
        if gray.shape != scene_previous.shape or not same_scene(scene_previous, gray) or color_cut(previous_preview, preview):
            return track_result(samples, gaps, "cut", stamp)
        scene_previous = gray
        previous_preview = preview
        if lost_at is not None and stamp - samples[-1]["timeMs"] > MAX_REACQUISITION_MS:
            break
        match = match_character(image, gray, previous_image, previous, bounds, recent, anchor, colors,
                                recovering=lost_at is not None)
        if match is None:
            if lost_at is None:
                lost_at = stamp
            continue
        bounds, recent, box, score = match
        if lost_at is not None:
            gaps.append({"startMs": lost_at, "endMs": stamp})
            lost_at = None
        samples.append({"timeMs": stamp, "box": [round(value, 5) for value in box], "basis": "tracked",
                        "score": round(score, 3)})
        if observe is not None:
            observe(stamp, image, box)
        previous = gray
        previous_image = image
    return track_result(samples, gaps, "tracked" if lost_at is None else "lost", lost_at)


def track_result(samples, gaps, status, stop_ms):
    """Keep skipped frames explicit without manufacturing bounding boxes."""
    result = {"samples": samples, "status": status, "stopMs": stop_ms}
    if gaps:
        result["gaps"] = gaps
    return result
